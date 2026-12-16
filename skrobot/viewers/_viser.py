from collections import OrderedDict
from contextlib import contextmanager
from functools import cached_property as _functools_cached_property
import inspect
import threading
import time
from typing import Dict
from typing import Optional
from typing import Union
import warnings
import webbrowser

import numpy as np
import trimesh
import viser
import viser.transforms as vtf

from skrobot.coordinates import CascadedCoords
from skrobot.coordinates import Coordinates
from skrobot.coordinates.math import matrix2quaternion
from skrobot.coordinates.math import matrix2rpy
from skrobot.coordinates.math import rotation_matrix_from_rpy
from skrobot.model.joint import _MimicJointHook
from skrobot.model.joint import FixedJoint
from skrobot.model.joint import MultiDoFJoint
from skrobot.model.link import Link
from skrobot.model.primitives import Axis
from skrobot.model.primitives import LineString
from skrobot.model.primitives import PointCloudLink
from skrobot.model.primitives import Sphere
from skrobot.model.robot_model import CascadedLink
from skrobot.model.robot_model import RobotModel
from skrobot.viewers._base import _InteractiveViewerMixin
from skrobot.viewers._manipulability_ellipse import ManipulabilityEllipse
from skrobot.viewers._path_utils import polyline_segment_colors
from skrobot.viewers._path_utils import polyline_segments


try:
    from cached_property import cached_property as _ext_cached_property
    _LIMB_DESCRIPTOR_TYPES = (
        property, _functools_cached_property, _ext_cached_property)
except ImportError:
    _LIMB_DESCRIPTOR_TYPES = (property, _functools_cached_property)


_CHECK_INTERVAL_NOT_GIVEN = object()

# ``SceneApi.add_line_segments`` took a screen-space ``line_width`` (in
# pixels) until viser 1.1, which replaced it with a world-space
# ``thickness``. Only the latter can express a line width in metres.
_LINE_SEGMENTS_SUPPORTS_THICKNESS = 'thickness' in inspect.signature(
    viser.SceneApi.add_line_segments).parameters

# Slider half-range around the current value for an unlimited entry of a
# planar / floating joint: a turn either way for a rotation (as for a
# continuous joint), this many metres for a translation.
_UNLIMITED_ROTATION_RANGE = 2 * np.pi
_UNLIMITED_TRANSLATION_RANGE = 2.0

# Color used for a ``LineString`` that carries no color of its own, matching
# the fallback used for uncolored point clouds.
_DEFAULT_LINE_COLOR = (0, 0, 0)


def _visual_alpha(visual):
    """Return the smallest alpha (0-255) carried by a trimesh visual.

    Parameters
    ----------
    visual : trimesh.visual.ColorVisuals or trimesh.visual.TextureVisuals
        Visual to inspect.

    Returns
    -------
    int
        Minimum alpha found, or 255 when the visual carries no alpha
        this function knows how to read (an alpha channel inside a base
        color texture is not inspected).
    """
    material = getattr(visual, 'material', None)
    if material is not None:
        color = getattr(material, 'main_color', None)
        if color is None or len(color) < 4:
            return 255
        return int(color[3])

    if getattr(visual, 'kind', None) not in ('face', 'vertex'):
        return 255
    colors = np.asarray(getattr(visual, 'vertex_colors', None))
    if colors.ndim != 2 or colors.shape[0] == 0 or colors.shape[1] < 4:
        return 255
    return int(colors[:, 3].min())


def _alpha_blended_mesh(mesh):
    """Make a translucent trimesh actually render translucent in viser.

    Viser ships meshes to the browser as GLB, and a glTF material
    defaults to ``alphaMode="OPAQUE"``: the alpha of ``face_colors`` or
    ``vertex_colors`` survives the export as ``COLOR_0`` but the renderer
    ignores it, so ``face_colors=(r, g, b, 128)`` comes out solid. This
    attaches a :class:`trimesh.visual.material.PBRMaterial` with
    ``alphaMode='BLEND'`` so the exported GLB asks for blending.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Mesh about to be handed to viser.

    Returns
    -------
    trimesh.Trimesh
        ``mesh`` itself when it is opaque or already blended, otherwise a
        copy carrying the blending material. The input is never modified.
    """
    visual = getattr(mesh, 'visual', None)
    if visual is None or _visual_alpha(visual) >= 255:
        return mesh

    material = getattr(visual, 'material', None)
    if material is not None:
        if getattr(material, 'alphaMode', None) == 'BLEND':
            return mesh
        if hasattr(material, 'to_pbr'):
            pbr = material.to_pbr()
        else:
            pbr = material.copy()
        pbr.alphaMode = 'BLEND'
        blended = mesh.copy()
        blended.visual.material = pbr
        return blended

    # ColorVisuals carries no material at all, so keep the RGBA as a
    # vertex attribute (still exported as COLOR_0) and put the blending
    # material beside it.
    vertex_colors = np.array(visual.vertex_colors, copy=True)
    blended = mesh.copy()
    blended.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(alphaMode='BLEND'))
    blended.visual.vertex_attributes['color'] = vertex_colors
    return blended


def _has_texture_image(meshes):
    """Return whether any of a link's visual meshes carries a texture image.

    Parameters
    ----------
    meshes : trimesh.Trimesh or list of trimesh.Trimesh or None
        A link's ``visual_mesh``.

    Returns
    -------
    bool
        True when a mesh's material has an image (meshes loaded under
        :func:`skrobot.utils.urdf.keep_texture`).
    """
    if meshes is None:
        return False
    if not isinstance(meshes, (list, tuple)):
        meshes = [meshes]
    for mesh in meshes:
        material = getattr(getattr(mesh, 'visual', None), 'material', None)
        if material is None:
            continue
        if getattr(material, 'image', None) is not None \
                or getattr(material, 'baseColorTexture', None) is not None:
            return True
    return False


class ViserViewer(_InteractiveViewerMixin):
    """Viser-based 3D viewer for scikit-robot.

    Parameters
    ----------
    draw_grid : bool
        Whether to draw the ground grid. Default is True.
    enable_ik : bool
        Whether to enable interactive IK controls. When enabled,
        transform controls are added for each detected end-effector
        and dragging them will solve IK in real-time. Default is False.
    enable_motion_planning : bool
        Whether to enable motion planning controls. When enabled,
        users can save waypoints, plan trajectories between them,
        and animate the results. Implicitly enables IK. Default is False.
    line_thickness : float
        World-space thickness, in metres, used to draw
        :class:`~skrobot.model.primitives.LineString` primitives.
        Default is 0.005. Requires viser >= 1.1; older viser draws
        lines with a fixed screen-space width and this value is
        ignored (a warning is emitted when a ``LineString`` is added).
    """

    _LIMB_ATTR_MAP = {
        'arm': ['arm', 'rarm'],
        'right_arm': ['rarm', 'right_arm'],
        'left_arm': ['larm', 'left_arm'],
        'right_leg': ['rleg', 'right_leg'],
        'left_leg': ['lleg', 'left_leg'],
        'head': ['head'],
        'torso': ['torso'],
    }

    _END_COORDS_ATTR_MAP = {
        'arm': ['arm_end_coords', 'rarm_end_coords', 'end_coords'],
        'right_arm': ['rarm_end_coords', 'right_arm_end_coords'],
        'left_arm': ['larm_end_coords', 'left_arm_end_coords'],
        'right_leg': ['rleg_end_coords', 'right_leg_end_coords'],
        'left_leg': ['lleg_end_coords', 'left_leg_end_coords'],
        'head': ['head_end_coords'],
        'torso': ['torso_end_coords'],
    }

    # Base-class limb aliases that resolve to the canonical abbreviated
    # limbs (rarm/larm/...).  Visited last during limb discovery so the
    # canonical name wins when de-duplicating identical chains.
    _LIMB_ALIAS_NAMES = (
        'arm', 'right_arm', 'left_arm', 'right_leg', 'left_leg')

    def __init__(
        self,
        draw_grid: bool = True,
        enable_ik: bool = False,
        enable_motion_planning: bool = False,
        line_thickness: float = 0.005,
    ):
        self._server = viser.ViserServer()
        self._line_thickness = float(line_thickness)
        self._linkid_to_handle = dict()
        self._linkid_to_link = dict()
        self._is_active = True
        self._joint_sliders = dict()
        # joint_name -> (joint, [slider per degree of freedom]) for planar
        # and floating joints, whose value is a vector.
        self._multi_dof_sliders = dict()
        self._joint_folders = dict()
        self._original_joint_limits = dict()  # joint_name -> (min, max)

        # Camera state shared across clients. ``_camera_view`` holds the
        # most recent (position, look_at, up) tuple set via set_camera so
        # that clients connecting later get the same view.
        self._camera_view = None
        self._camera_connect_registered = False

        # Motion planning implies IK
        self._enable_motion_planning = enable_motion_planning
        if enable_motion_planning:
            enable_ik = True

        # IK state
        self._enable_ik = enable_ik
        # robot_id -> {group_name -> target_info}
        self._ik_targets: Dict[int, Dict[str, dict]] = {}
        # robot_id -> RobotModel
        self._robot_models: Dict[int, RobotModel] = {}
        self._updating_from_ik = False
        self._updating_slider_limits = False

        # Batch IK state
        # robot_id -> {group_name -> solver}
        self._batch_ik_solvers: Dict[int, Dict[str, object]] = {}
        # Synchronous NumPy batch solvers, used as an instant stopgap while
        # the (faster) JAX solver is still building / JIT-warming in the
        # background, so the very first gizmo drag already moves the robot.
        # (robot_id, group_name) -> solver
        self._numpy_batch_solvers: Dict[tuple, object] = {}
        self._batch_ik_samples = None

        # JAX availability check (done once at init)
        self._jax_available = False
        try:
            from skrobot.backend import list_backends
            self._jax_available = 'jax' in list_backends()
        except Exception:
            pass
        # Backend used for the interactive batch-IK fallback that catches
        # single-shot IK failures (e.g. near singularities). JAX is much
        # faster (JIT + parallel restarts), but the always-present NumPy
        # backend works too, so the gizmo stays responsive even without JAX.
        self._batch_ik_backend = 'jax' if self._jax_available else 'numpy'
        # Show the "install JAX for speed" hint only once.
        self._jax_hint_shown = False

        # Throttling for IK callbacks
        self._last_ik_time: Dict[tuple, float] = {}  # (robot_id, group_name) -> timestamp
        self._ik_throttle_interval = 0.05  # 50ms throttle

        # Thread safety for IK solver creation
        self._ik_lock = threading.Lock()
        self._solver_creating_keys: set = set()

        # Motion planning state
        self._waypoints = []  # list of dicts: {'angle_vector': ndarray, 'group_angles': dict}
        self._selected_planning_group = None
        self._planned_trajectory = None  # ndarray (n_steps, n_joints)
        self._trajectory_ghost_handles = []  # viser handles for trajectory ghosts
        self._waypoint_ghost_handles = []  # viser handles for waypoint ghosts
        self._is_planning = False
        self._is_animating = False
        self._animation_thread = None
        self._planning_thread = None
        self._mp_lock = threading.Lock()
        self._cached_mp_solver = None
        self._cached_mp_solver_type = None

        # Solver warmup state
        self._warmup_thread = None
        self._warmup_in_progress = False
        self._warmup_config_hash = None  # Track config to avoid redundant warmups

        # Collision visualization state
        self._obstacle_link_ids: set = set()  # link IDs that are obstacles
        self._obstacle_original_colors: Dict[str, tuple] = {}  # link_id -> original RGB
        self._obstacle_collision_state: Dict[str, bool] = {}  # link_id -> is_colliding
        self._collision_check_enabled = False
        self._collision_distance_threshold = 0.02  # meters
        # Cache for robot collision spheres (local coordinates)
        self._collision_spheres_cache = None  # list of (link, local_centers, radii)

        # Obstacle management state
        self._managed_obstacles: Dict[str, dict] = {}  # name -> obstacle info
        self._obstacle_counter = 0  # for generating unique names
        self._selected_obstacle: Optional[str] = None  # currently selected obstacle name
        self._obstacle_transform_control = None  # current transform control handle

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def has_exit(self):
        return not self.is_active

    def close(self):
        self._is_active = False
        self._server.stop()

    def wait_until_close(
        self,
        redraw=True,
        interval=0.1,
        message='==> Press Ctrl-C in this terminal to stop the viser server',
        check_interval=_CHECK_INTERVAL_NOT_GIVEN,
    ):
        """Block until the viewer is closed.

        The Viser HTTP/WebSocket server runs in a background thread, so a
        plain ``python my_robot.py`` script would otherwise exit immediately
        and tear the server down. Call this at the end of such a script to
        keep the viewer alive; it returns when :meth:`close` is called or the
        user interrupts with Ctrl-C.

        This method intentionally does not reuse
        :meth:`skrobot.viewers._base._InteractiveViewerMixin.wait_until_close`:
        that helper calls :meth:`redraw` on a timer while waiting, but
        ``ViserViewer.redraw()`` can run IK/collision updates and is not a
        cheap event pump.

        Parameters
        ----------
        redraw : bool, optional
            Accepted for cross-backend API compatibility, but ignored.
            The browser client renders continuously, so there is no local
            window event loop to pump from Python.
        interval : float, optional
            Polling interval in seconds. Default ``0.1``.
        message : str or None, optional
            Message printed once before waiting starts. Pass ``None`` to
            suppress it. The default differs from the mixin's
            ``'Press [q] to close window'`` text because this backend runs
            a browser client plus background server, not a keyboard-driven
            native window.
        check_interval : float, optional
            Deprecated alias for ``interval``. Passing this emits a
            ``DeprecationWarning``. Passing both ``interval`` and
            ``check_interval`` raises ``TypeError``.
        """
        if check_interval is not _CHECK_INTERVAL_NOT_GIVEN:
            if interval != 0.1:
                raise TypeError(
                    "wait_until_close() got both 'interval' and deprecated "
                    "'check_interval'. Use only 'interval'.")
            warnings.warn(
                "'check_interval' is deprecated; use 'interval' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            interval = check_interval
        if message:
            print(message)
        try:
            while self._is_active:
                time.sleep(interval)
        except KeyboardInterrupt:
            self.close()

    def set_camera(self, angles=None, distance=None, center=None,
                   resolution=None, fov=None, coords_or_transform=None):
        """Set the camera pose for every connected viser client.

        The signature mirrors
        :meth:`skrobot.viewers.PyrenderViewer.set_camera` so the same call
        site works for any viewer backend. The euler-angle convention
        (``trimesh.transformations.euler_matrix``) matches the trimesh and
        pyrender viewers. The resolved view is applied to all currently
        connected clients and stored so that clients which connect later
        receive the same view.

        Parameters
        ----------
        angles : array-like, optional
            Camera orientation as XYZ euler angles in radians.
        distance : float, optional
            Distance from the camera to the look-at center. When omitted it
            is estimated from the scene's bounding box so the geometry fits
            in view.
        center : array-like, optional
            World point the camera looks at. Defaults to the center of the
            bounding box of the geometry currently in the scene.
        resolution : array-like, optional
            Accepted for signature compatibility with the other viewers;
            the viser client controls its own framebuffer resolution, so
            this value is unused.
        fov : array-like, optional
            Horizontal/vertical field of view in degrees, used only to
            estimate ``distance`` when it is not given. Default (60, 45).
        coords_or_transform : Coordinates or (4, 4) array-like, optional
            Explicit camera world pose. Overrides ``angles`` / ``distance``
            / ``center`` when provided.
        """
        view = self._resolve_camera_view(
            angles, distance, center, fov, coords_or_transform)
        if view is None:
            return
        self._camera_view = view
        for client in self._server.get_clients().values():
            self._apply_camera_view(client, view)
        self._register_camera_on_connect()

    def _resolve_camera_view(self, angles, distance, center, fov,
                             coords_or_transform):
        """Resolve set_camera arguments to a (position, look_at, up) tuple.

        Returns None when there is not enough information to position the
        camera (e.g. neither ``angles`` nor ``coords_or_transform`` given).
        """
        from trimesh import transformations

        if coords_or_transform is not None:
            if isinstance(coords_or_transform, Coordinates):
                transform = coords_or_transform.worldcoords().T()
            else:
                transform = np.asarray(coords_or_transform, dtype=np.float64)
            position = transform[:3, 3]
            forward = -transform[:3, 2]
            up = transform[:3, 1]
            return position, position + forward, up

        if angles is None:
            return None

        rotation = transformations.euler_matrix(*angles)[:3, :3]
        points = self._collect_world_points()
        if center is not None:
            center_w = np.asarray(center, dtype=np.float64)
        elif points is not None:
            center_w = points.min(axis=0) + 0.5 * np.ptp(points, axis=0)
        else:
            center_w = np.zeros(3, dtype=np.float64)

        if distance is None:
            if points is not None and len(points) > 1:
                radius = 0.5 * float(np.linalg.norm(np.ptp(points, axis=0)))
                fov_arr = np.array([60.0, 45.0]) if fov is None else \
                    np.asarray(fov, dtype=np.float64)
                half_fov = np.radians(float(np.min(fov_arr))) / 2.0
                distance = max(radius / max(np.tan(half_fov), 1e-6), 1e-3)
            else:
                distance = 1.0

        z_axis = rotation[:, 2]
        position = center_w + distance * z_axis
        up = rotation[:, 1]
        return position, center_w, up

    def _collect_world_points(self):
        """Return world-frame points spanning the scene geometry.

        Used to derive the camera look-at center and a fit distance. Each
        link contributes the eight corners of its visual mesh's bounding
        box (transformed to world), or just its origin when no mesh bounds
        are available. Returns None when the scene is empty.
        """
        points = []
        for link_id, link in self._linkid_to_link.items():
            try:
                translation = np.asarray(link.worldpos(), dtype=np.float64)
                rotation = np.asarray(link.worldrot(), dtype=np.float64)
            except Exception:
                continue
            mesh = None
            try:
                mesh = link.concatenated_visual_mesh
            except Exception:
                mesh = None
            bounds = getattr(mesh, 'bounds', None)
            if bounds is not None:
                lower, upper = bounds
                for cx in (lower[0], upper[0]):
                    for cy in (lower[1], upper[1]):
                        for cz in (lower[2], upper[2]):
                            local = np.array([cx, cy, cz], dtype=np.float64)
                            points.append(rotation.dot(local) + translation)
            else:
                points.append(translation)
        if not points:
            return None
        return np.asarray(points, dtype=np.float64)

    @staticmethod
    def _apply_camera_view(client, view):
        position, look_at, up = view
        client.camera.position = tuple(float(v) for v in position)
        client.camera.look_at = tuple(float(v) for v in look_at)
        client.camera.up_direction = tuple(float(v) for v in up)

    def _register_camera_on_connect(self):
        """Apply the stored camera view to clients that connect later."""
        if self._camera_connect_registered:
            return
        self._camera_connect_registered = True

        @self._server.on_client_connect
        def _apply_stored_camera(client):
            if self._camera_view is not None:
                self._apply_camera_view(client, self._camera_view)

    def _get_limb_attribute(self, robot_model, group_name, attr_name):
        """Get an attribute from a robot model's limb for a given group.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model to search.
        group_name : str
            The group name (e.g., 'arm', 'right_arm').
        attr_name : str
            The attribute to retrieve from the limb (e.g., 'end_coords',
            'link_list').

        Returns
        -------
        object or None
            The attribute value if found, None otherwise.
        """
        limb_attrs = self._LIMB_ATTR_MAP.get(group_name, [group_name])
        for limb_attr in limb_attrs:
            try:
                if hasattr(robot_model, limb_attr):
                    limb = getattr(robot_model, limb_attr)
                    if hasattr(limb, attr_name):
                        return getattr(limb, attr_name)
            except NotImplementedError:
                continue
        return None

    @staticmethod
    def _update_handle_pose(handle, pos, rot):
        """Update a viser handle's position and orientation.

        Parameters
        ----------
        handle : object
            A viser scene handle with ``position`` and ``wxyz`` attributes.
        pos : numpy.ndarray
            Position (3,).
        rot : numpy.ndarray
            Rotation matrix (3, 3).
        """
        handle.position = pos
        handle.wxyz = matrix2quaternion(rot)

    @contextmanager
    def _ik_update_guard(self):
        """Context manager that sets ``_updating_from_ik`` while active."""
        self._updating_from_ik = True
        try:
            yield
        finally:
            self._updating_from_ik = False

    @staticmethod
    @contextmanager
    def _preserved_angle_vector(robot_model, update_links=True):
        """Context manager that saves and restores a robot's angle vector.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model whose angle vector is preserved.
        update_links : bool
            Whether to force-update all links after restoring.
            Default is True.
        """
        original_av = robot_model.angle_vector().copy()
        try:
            yield
        finally:
            robot_model.angle_vector(original_av)
            if update_links:
                for link in robot_model.link_list:
                    link.update(force=True)

    def _check_ik_guard(self, robot_id, group_name):
        """Check IK preconditions and return the target if valid.

        Returns None if the call should be skipped (updating from IK,
        throttled, or target not found).

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.

        Returns
        -------
        dict or None
            Target info dict if the IK call should proceed, None otherwise.
        """
        if self._updating_from_ik:
            return None
        if self._is_throttled(robot_id, group_name):
            return None
        return self._get_ik_target(robot_id, group_name)

    def _find_existing_end_coords(self, robot_model: RobotModel, group_name: str):
        """Find existing end_coords in robot model for a given group.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model to search.
        group_name : str
            The group name (e.g., 'arm', 'right_arm', 'left_arm', 'head').

        Returns
        -------
        CascadedCoords or None
            The existing end_coords if found, None otherwise.
        """
        attr_candidates = self._END_COORDS_ATTR_MAP.get(
            group_name, [f'{group_name}_end_coords'])
        for attr_name in attr_candidates:
            if hasattr(robot_model, attr_name):
                end_coords = getattr(robot_model, attr_name)
                if isinstance(end_coords, CascadedCoords):
                    return end_coords

        end_coords = self._get_limb_attribute(
            robot_model, group_name, 'end_coords')
        if isinstance(end_coords, CascadedCoords):
            return end_coords
        return None

    def _find_existing_link_list(self, robot_model: RobotModel, group_name: str):
        """Find existing link_list in robot model for a given group.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model to search.
        group_name : str
            The group name (e.g., 'arm', 'right_arm', 'left_arm', 'head').

        Returns
        -------
        list or None
            The existing link_list if found, None otherwise.
        """
        link_list = self._get_limb_attribute(
            robot_model, group_name, 'link_list')
        if link_list:
            return list(link_list)
        return None

    @staticmethod
    def _is_unsuitable_ik_group(group_name, links):
        """Whether a chain should be excluded from interactive IK controls.

        Skips torso-only chains, grippers, and chains with fewer than three
        links.  ``links`` may be a list of link names (geometry groups) or a
        list of link objects (model limbs); only its length is used.
        """
        if 'gripper' in group_name:
            return True
        if 'torso' in group_name and 'arm' not in group_name:
            return True
        return len(links) < 3

    def _discover_model_limbs(self, robot_model):
        """Discover limbs declared on the robot model.

        Enumerates every property / cached_property that returns a
        ``RobotModel`` exposing a non-empty ``link_list`` and a
        ``CascadedCoords`` ``end_coords``.  This is how a robot model
        advertises kinematic chains - including ones geometry detection
        cannot infer, such as a parallel-link lifter folded into a
        whole-body arm (``rarm_whole_body``).

        Parameters
        ----------
        robot_model : RobotModel
            The robot model to inspect.

        Returns
        -------
        collections.OrderedDict
            ``{attr_name: (link_list, end_coords)}``.  Canonical limb
            names are visited before their aliases.
        """
        found = OrderedDict()
        model_cls = type(robot_model)
        names = [n for n in dir(model_cls) if not n.startswith('_')]
        # Visit canonical names before aliases so de-duplication keeps the
        # canonical group name (e.g. ``rarm`` over ``right_arm`` / ``arm``).
        names.sort(key=lambda n: (n in self._LIMB_ALIAS_NAMES, n))
        for name in names:
            descriptor = getattr(model_cls, name, None)
            if not isinstance(descriptor, _LIMB_DESCRIPTOR_TYPES):
                continue
            try:
                limb = getattr(robot_model, name)
            except Exception:
                continue
            if not isinstance(limb, RobotModel) or limb is robot_model:
                continue
            link_list = getattr(limb, 'link_list', None)
            end_coords = getattr(limb, 'end_coords', None)
            if not link_list or not isinstance(end_coords, CascadedCoords):
                continue
            found[name] = (list(link_list), end_coords)
        return found

    def _resolve_ik_groups(self, robot_model, ik_groups):
        """Resolve detected groups and model limbs to concrete IK chains.

        Limbs the robot model declares as ``RobotModel`` attributes are
        resolved first so their canonical name wins, then geometry-detected
        groups fill in any chains the model did not declare.  Entries whose
        movable-joint set duplicates an already-collected chain are dropped,
        so aliases (``arm`` / ``right_arm`` / ``rarm``) do not create repeated
        controls.  Torso-only chains, grippers, and chains with fewer than
        three movable joints are filtered out uniformly across both sources.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model being set up.
        ik_groups : dict
            ``{group_name: (group_data, end_coords_info)}`` from geometry
            detection.

        Returns
        -------
        collections.OrderedDict
            ``{group_name: (link_list, end_coords)}``.
        """
        resolved = OrderedDict()
        seen_joint_sets = set()

        def joint_key(link_list):
            return frozenset(
                id(link.joint) for link in link_list
                if getattr(link, 'joint', None) is not None)

        def add(group_name, link_list, end_coords):
            if not link_list or end_coords is None:
                return
            key = joint_key(link_list)
            if not key or key in seen_joint_sets:
                return
            seen_joint_sets.add(key)
            resolved[group_name] = (list(link_list), end_coords)

        # 1. Limbs the robot model declares as RobotModel attributes are
        #    authoritative: they win the canonical group name when their
        #    joint set also shows up as a geometry-detected group.  They are
        #    filtered with the same rules as the geometry groups (which were
        #    already filtered in _setup_ik_controls).
        for group_name, (link_list, end_coords) in \
                self._discover_model_limbs(robot_model).items():
            if self._is_unsuitable_ik_group(group_name, link_list):
                continue
            add(group_name, link_list, end_coords)

        # 2. Geometry-detected groups fill in chains the model did not
        #    declare (e.g. for models loaded straight from a URDF).
        for group_name, (group_data, ec_info) in ik_groups.items():
            link_list = self._find_existing_link_list(robot_model, group_name)
            if link_list is None:
                link_names = group_data.get('links', [])
                link_list = []
                for name in link_names:
                    for link in robot_model.link_list:
                        if link.name == name:
                            link_list.append(link)
                            break
            if not link_list:
                continue

            end_coords = self._find_existing_end_coords(robot_model, group_name)
            if end_coords is None:
                link_names = group_data.get('links', [])
                default_parent = (
                    link_names[-1] if link_names else link_list[-1].name)
                parent_link_name = ec_info.get('parent_link', default_parent)
                parent_link = None
                for link in robot_model.link_list:
                    if link.name == parent_link_name:
                        parent_link = link
                        break
                if parent_link is None:
                    parent_link = link_list[-1]
                end_coords = CascadedCoords(
                    parent=parent_link,
                    pos=ec_info.get('pos', [0.0, 0.0, 0.0]),
                    rot=ec_info.get('rot'),
                    name=f"{group_name}_end_coords",
                )
            add(group_name, link_list, end_coords)

        return resolved

    def _setup_ik_controls(self, robot_model: RobotModel):
        """Set up interactive IK controls for detected end-effectors."""
        from skrobot.urdf.robot_class_generator import generate_groups_from_geometry

        robot_id = id(robot_model)
        self._robot_models[robot_id] = robot_model
        self._ik_targets[robot_id] = {}
        self._batch_ik_solvers[robot_id] = {}

        # Detect groups from geometry
        groups, end_effectors, end_coords_info, _ = generate_groups_from_geometry(
            robot_model
        )

        # Filter geometry-detected groups suitable for IK.  The same
        # suitability rules are applied to model-declared limbs in
        # _resolve_ik_groups via _is_unsuitable_ik_group.
        ik_groups = {}
        for group_name, group_data in groups.items():
            if group_data is None:
                continue
            if self._is_unsuitable_ik_group(
                    group_name, group_data.get('links', [])):
                continue
            ik_groups[group_name] = (group_data, end_coords_info.get(group_name, {}))

        # Get robot display name
        robot_name = getattr(robot_model, 'name', None) or f"robot_{robot_id}"

        # Resolve detected groups to concrete (link_list, end_coords) and
        # augment with limbs the robot model declares directly as RobotModel
        # attributes (e.g. ``rarm``, ``rarm_whole_body``, ``torso``).  Model
        # declared limbs are how a robot exposes chains that geometry
        # detection cannot infer - such as a parallel-link lifter folded into
        # a whole-body arm chain.
        resolved_groups = self._resolve_ik_groups(robot_model, ik_groups)

        if not resolved_groups:
            return

        # Create transform control for each group inside IK Controls folder
        with self._ik_controls_folder:
            for group_name, (link_list, end_coords) in resolved_groups.items():
                # Add transform control at end-effector position
                ee_pos = end_coords.worldpos()
                ee_rot = end_coords.worldrot()

                # NOTE: the node name MUST start with a leading slash.
                # viser normalizes the scene-node name to "/<name>" (so the
                # browser knows the node and sends drag updates using the
                # slashed name), but it registers the drag-update handler
                # under the *un-normalized* name as passed. If we pass
                # "ik_target/..." (no slash), the handler key
                # ("ik_target/...") never matches the slashed name the
                # browser sends, so on_update/on_drag_start silently never
                # fire and dragging the gizmo does nothing.
                control = self._server.scene.add_transform_controls(
                    f"/ik_target/{robot_name}/{group_name}",
                    scale=0.1,
                    position=ee_pos,
                    wxyz=matrix2quaternion(ee_rot),
                )

                # Add visibility checkbox for this target
                visibility_checkbox = self._server.gui.add_checkbox(
                    f"Show {robot_name}/{group_name}", initial_value=True
                )

                def make_visibility_callback(ctrl, checkbox):
                    def callback(_):
                        ctrl.visible = checkbox.value
                    return callback

                visibility_checkbox.on_update(
                    make_visibility_callback(control, visibility_checkbox)
                )

                # Add numeric input fields for position and rotation
                with self._server.gui.add_folder(
                    f"{robot_name}/{group_name} Target",
                    expand_by_default=False,
                ):
                    # Position inputs (in meters)
                    pos_x = self._server.gui.add_number(
                        "X [m]", initial_value=float(ee_pos[0]), step=0.01
                    )
                    pos_y = self._server.gui.add_number(
                        "Y [m]", initial_value=float(ee_pos[1]), step=0.01
                    )
                    pos_z = self._server.gui.add_number(
                        "Z [m]", initial_value=float(ee_pos[2]), step=0.01
                    )

                    # Get initial RPY from rotation matrix
                    # matrix2rpy returns [roll, pitch, yaw]
                    roll_init, pitch_init, yaw_init = matrix2rpy(ee_rot)

                    # Rotation inputs (in degrees for user convenience)
                    roll_input = self._server.gui.add_number(
                        "Roll [deg]",
                        initial_value=float(np.rad2deg(roll_init)),
                        step=1.0,
                    )
                    pitch_input = self._server.gui.add_number(
                        "Pitch [deg]",
                        initial_value=float(np.rad2deg(pitch_init)),
                        step=1.0,
                    )
                    yaw_input = self._server.gui.add_number(
                        "Yaw [deg]",
                        initial_value=float(np.rad2deg(yaw_init)),
                        step=1.0,
                    )

                # Create manipulability ellipse
                manip_ellipse = ManipulabilityEllipse(
                    server=self._server,
                    robot_model=robot_model,
                    link_list=link_list,
                    root_node_name=f"/manipulability/{robot_name}/{group_name}",
                    target_link=end_coords.parent,
                    scaling_factor=0.2,
                    visible=False,  # Hidden by default
                    wireframe=True,
                    color=(200, 200, 255),
                )

                # Add manipulability checkbox in target folder
                with self._server.gui.add_folder(
                    f"{robot_name}/{group_name} Manipulability",
                    expand_by_default=False,
                ):
                    manip_checkbox = self._server.gui.add_checkbox(
                        "Show Ellipsoid", initial_value=False
                    )
                    manip_scale = self._server.gui.add_slider(
                        "Scale", min=0.05, max=1.0, step=0.05, initial_value=0.2
                    )
                    manip_value_text = self._server.gui.add_text(
                        "Manipulability", initial_value="0.000"
                    )

                    def make_manip_visibility_callback(ellipse, checkbox):
                        def callback(_):
                            ellipse.set_visibility(checkbox.value)
                            if checkbox.value:
                                ellipse.update()
                        return callback

                    manip_checkbox.on_update(
                        make_manip_visibility_callback(manip_ellipse, manip_checkbox)
                    )

                    def make_manip_scale_callback(ellipse, slider):
                        def callback(_):
                            ellipse.set_scaling_factor(slider.value)
                        return callback

                    manip_scale.on_update(
                        make_manip_scale_callback(manip_ellipse, manip_scale)
                    )

                # Store target info
                self._ik_targets[robot_id][group_name] = {
                    'link_list': link_list,
                    'end_coords': end_coords,
                    'control': control,
                    'visibility_checkbox': visibility_checkbox,
                    'pos_inputs': (pos_x, pos_y, pos_z),
                    'rot_inputs': (roll_input, pitch_input, yaw_input),
                    'robot_model': robot_model,
                    'manipulability_ellipse': manip_ellipse,
                    'manipulability_checkbox': manip_checkbox,
                    'manipulability_text': manip_value_text,
                }

                # Callback for when control is moved (updates numeric inputs)
                def make_ik_callback(rid, gname):
                    def callback(_):
                        self._solve_ik(rid, gname)
                    return callback

                control.on_update(make_ik_callback(robot_id, group_name))

                # Callback for numeric input changes
                def make_numeric_ik_callback(rid, gname):
                    def callback(_):
                        self._solve_ik_from_numeric(rid, gname)
                    return callback

                numeric_callback = make_numeric_ik_callback(robot_id, group_name)
                pos_x.on_update(numeric_callback)
                pos_y.on_update(numeric_callback)
                pos_z.on_update(numeric_callback)
                roll_input.on_update(numeric_callback)
                pitch_input.on_update(numeric_callback)
                yaw_input.on_update(numeric_callback)

    def _get_ik_target(self, robot_id, group_name):
        """Get IK target info dict, or None if not found.

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.

        Returns
        -------
        dict or None
            Target info dict if found, None otherwise.
        """
        robot_targets = self._ik_targets.get(robot_id)
        if robot_targets is None:
            return None
        return robot_targets.get(group_name)

    def _is_throttled(self, robot_id, group_name):
        """Return True if this IK call should be skipped (throttled).

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.

        Returns
        -------
        bool
            True if the call should be throttled.
        """
        now = time.time()
        key = (robot_id, group_name)
        if now - self._last_ik_time.get(key, 0) < self._ik_throttle_interval:
            return True
        self._last_ik_time[key] = now
        return False

    def _update_pose_inputs(self, target, pos, rot):
        """Update numeric pos/rot input fields for a target.

        Parameters
        ----------
        target : dict
            IK target info dict.
        pos : numpy.ndarray
            Position (3,).
        rot : numpy.ndarray
            Rotation matrix (3, 3).
        """
        pos_inputs = target['pos_inputs']
        for i in range(3):
            pos_inputs[i].value = float(pos[i])
        roll, pitch, yaw = matrix2rpy(rot)
        rot_inputs = target['rot_inputs']
        rot_inputs[0].value = float(np.rad2deg(roll))
        rot_inputs[1].value = float(np.rad2deg(pitch))
        rot_inputs[2].value = float(np.rad2deg(yaw))

    def _run_ik(self, robot_id, group_name, target_pos, target_rot):
        """Core IK solving: regular IK with batch IK fallback.

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.
        target_pos : numpy.ndarray
            Target position (3,).
        target_rot : numpy.ndarray
            Target rotation matrix (3, 3).

        Returns
        -------
        numpy.ndarray, bool, or None
            Joint angles if successful, False or None otherwise.
        """
        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            return None
        robot_model = target['robot_model']
        target_coords = Coordinates(pos=target_pos, rot=target_rot)
        constrain_rot = self._ik_constrain_rotation.value

        result = robot_model.inverse_kinematics(
            target_coords,
            link_list=target['link_list'],
            move_target=target['end_coords'],
            rotation_mask=constrain_rot,
            stop=30,
            revert_if_fail=True,
            warn_if_fail=False,
        )
        if result is False or result is None:
            # Single-shot IK failed (often a local minimum / singularity).
            # Retry with the batch solver, which tries many random restarts.
            # Uses JAX when available, otherwise the NumPy backend.
            result = self._solve_ik_batch(
                robot_id, group_name, target_pos, target_rot)
        return result

    def _solve_ik(self, robot_id: int, group_name: str):
        """Solve IK for a group when its transform control is moved."""
        target = self._check_ik_guard(robot_id, group_name)
        if target is None:
            return

        control = target['control']
        target_pos = np.array(control.position)
        target_rot = vtf.SO3(control.wxyz).as_matrix()

        result = self._run_ik(robot_id, group_name, target_pos, target_rot)

        if result is not False and result is not None:
            self.redraw()
            self._sync_joint_sliders(robot_id)
            self._sync_ik_targets(robot_id, exclude=group_name)
            self._sync_numeric_inputs(robot_id, group_name)
            self._update_manipulability_ellipse(robot_id, group_name)
            self._update_dynamic_joint_limits(robot_id)
        else:
            # IK failed: refresh cached worldcoords after revert_if_fail,
            # and update mesh handles only.  Do NOT call redraw() here
            # because it would _sync_ik_targets without exclude, which
            # snaps the user's dragged control back to the current EE pose.
            for link in target['robot_model'].link_list:
                link.update(force=True)
            for link_id, handle in self._linkid_to_handle.items():
                link = self._linkid_to_link[link_id]
                self._update_handle_pose(
                    handle, link.worldpos(), link.worldrot())

    def _update_manipulability_ellipse(self, robot_id: int, group_name: str):
        """Update the manipulability ellipse for a given IK target.

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.
        """
        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            return

        manip_ellipse = target.get('manipulability_ellipse')
        manip_text = target.get('manipulability_text')
        manip_checkbox = target.get('manipulability_checkbox')

        if manip_ellipse is not None:
            # Only update if visible
            if manip_checkbox is not None and manip_checkbox.value:
                manip_ellipse.update()
                # Update manipulability text
                if manip_text is not None:
                    manip_text.value = f"{manip_ellipse.manipulability:.4f}"

    def _update_all_manipulability_ellipses(self, robot_id: int):
        """Update all manipulability ellipses for a robot.

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        """
        robot_targets = self._ik_targets.get(robot_id)
        if robot_targets is None:
            return

        for group_name in robot_targets:
            self._update_manipulability_ellipse(robot_id, group_name)

    def _solve_ik_from_numeric(self, robot_id: int, group_name: str):
        """Solve IK when numeric input fields are changed."""
        target = self._check_ik_guard(robot_id, group_name)
        if target is None:
            return

        # Build target from numeric inputs
        pos_inputs = target['pos_inputs']
        target_pos = np.array([
            pos_inputs[0].value,
            pos_inputs[1].value,
            pos_inputs[2].value,
        ])
        rot_inputs = target['rot_inputs']
        roll = np.deg2rad(rot_inputs[0].value)
        pitch = np.deg2rad(rot_inputs[1].value)
        yaw = np.deg2rad(rot_inputs[2].value)
        target_rot = rotation_matrix_from_rpy([yaw, pitch, roll])

        result = self._run_ik(robot_id, group_name, target_pos, target_rot)

        if result is not False and result is not None:
            self.redraw()
            self._sync_joint_sliders(robot_id)
            # Update the transform control to match numeric inputs
            with self._ik_update_guard():
                self._update_handle_pose(
                    target['control'], target_pos, target_rot)
            self._sync_ik_targets(robot_id, exclude=group_name)
            self._update_manipulability_ellipse(robot_id, group_name)
            self._update_dynamic_joint_limits(robot_id)
        else:
            self._revert_ik_target(robot_id, group_name)

    def _revert_ik_target(self, robot_id: int, group_name: str):
        """Revert IK target to current end-effector pose when IK fails."""
        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            return

        pos = target['end_coords'].worldpos()
        rot = target['end_coords'].worldrot()

        with self._ik_update_guard():
            self._update_handle_pose(target['control'], pos, rot)
            self._update_pose_inputs(target, pos, rot)

    def _sync_numeric_inputs(self, robot_id: int, group_name: str):
        """Sync numeric input fields with the transform control position."""
        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            return

        control = target['control']
        pos = np.array(control.position)
        rot = vtf.SO3(control.wxyz).as_matrix()

        with self._ik_update_guard():
            self._update_pose_inputs(target, pos, rot)

    def _maybe_show_jax_hint(self):
        """Print a one-time hint that installing JAX speeds up batch IK.

        Shown in red when the interactive IK falls back to the NumPy batch
        solver (i.e. JAX is not installed). NumPy works but JAX is much
        faster for the random-restart batch solve.
        """
        if self._jax_hint_shown or self._jax_available:
            return
        self._jax_hint_shown = True
        # ANSI red; falls back gracefully if the terminal ignores it.
        print(
            "\033[31m[ViserViewer IK] Using the NumPy batch-IK fallback. "
            "Install JAX for much faster interactive IK: "
            "pip install jax jaxlie\033[0m",
            flush=True)

    def _get_numpy_stopgap_solver(self, robot_id, group_name):
        """Return a synchronous NumPy batch IK solver, creating it on demand.

        Used as an instant fallback while the JAX solver is still building /
        JIT-warming in a background thread, so interactive IK responds from
        the first gizmo drag. NumPy solvers build quickly and need no warmup.

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.

        Returns
        -------
        callable or None
            The NumPy batch IK solver, or None if creation failed.
        """
        key = (robot_id, group_name)
        solver = self._numpy_batch_solvers.get(key)
        if solver is not None:
            return solver

        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            return None
        try:
            from skrobot.kinematics.differentiable import create_batch_ik_solver
            solver = create_batch_ik_solver(
                target['robot_model'], target['link_list'],
                target['end_coords'], backend_name='numpy')
        except Exception as e:
            print("[Batch IK] Failed to create NumPy stopgap solver: "
                  "{}".format(e))
            return None
        self._numpy_batch_solvers[key] = solver
        return solver

    def _get_or_create_solver(self, robot_id, group_name,
                              target_pos, target_rot, current_angles):
        """Get an existing batch IK solver, or start async creation.

        If the solver does not exist yet, a background thread is spawned to
        create and JIT-warm it.  The caller receives ``None`` immediately so
        that the Viser callback thread is never blocked for seconds (which
        would cause race conditions with concurrent ``inverse_kinematics``
        calls that use ``revert_if_fail``).

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.
        target_pos : numpy.ndarray
            Target position (3,) used for JIT warmup.
        target_rot : numpy.ndarray
            Target rotation matrix (3, 3) used for JIT warmup.
        current_angles : numpy.ndarray
            Current joint angles used for JIT warmup.

        Returns
        -------
        callable or None
            The batch IK solver if already available, None otherwise.
        """
        # Fast path: solver already exists (no lock needed)
        robot_solvers = self._batch_ik_solvers.get(robot_id, {})
        if group_name in robot_solvers:
            return robot_solvers[group_name]

        solver_key = (robot_id, group_name)

        with self._ik_lock:
            # Double-check after acquiring lock
            robot_solvers = self._batch_ik_solvers.get(robot_id, {})
            if group_name in robot_solvers:
                return robot_solvers[group_name]
            if solver_key in self._solver_creating_keys:
                # Background thread is already creating this solver
                return None
            self._solver_creating_keys.add(solver_key)

        # Capture immutable data for the background thread
        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            with self._ik_lock:
                self._solver_creating_keys.discard(solver_key)
            return None

        warmup_pos = target_pos.copy()
        warmup_rot = target_rot.copy()
        warmup_angles = current_angles.copy()
        robot_model = target['robot_model']
        link_list = target['link_list']
        end_coords = target['end_coords']
        backend = self._batch_ik_backend

        if backend == 'numpy':
            # The NumPy backend builds quickly and needs no JIT warmup, so
            # create it synchronously. This lets the very first gizmo drag
            # already benefit from the batch fallback (no "first drag does
            # nothing" delay that the JAX background path has).
            self._maybe_show_jax_hint()
            try:
                from skrobot.kinematics.differentiable import create_batch_ik_solver
                solver = create_batch_ik_solver(
                    robot_model, link_list, end_coords,
                    backend_name='numpy',
                )
            except Exception as e:
                print("[Batch IK] Failed to create NumPy solver: {}".format(e))
                with self._ik_lock:
                    self._solver_creating_keys.discard(solver_key)
                return None
            with self._ik_lock:
                if robot_id not in self._batch_ik_solvers:
                    self._batch_ik_solvers[robot_id] = {}
                self._batch_ik_solvers[robot_id][group_name] = solver
                self._solver_creating_keys.discard(solver_key)
            return solver

        def _create_solver_background():
            try:
                from skrobot.kinematics.differentiable import create_batch_ik_solver
                print(f"[Batch IK] Creating JAX solver for {group_name}...")
                t0 = time.time()
                solver = create_batch_ik_solver(
                    robot_model, link_list, end_coords,
                    backend_name='jax',
                )
                t1 = time.time()
                print(f"[Batch IK] Solver created "
                      f"({(t1 - t0) * 1000:.0f}ms), warming up JIT...")

                dummy_pos = warmup_pos.reshape(1, 3)
                dummy_rot = warmup_rot.reshape(1, 3, 3)
                dummy_angles = warmup_angles.reshape(1, -1)
                warmup_attempts = 50
                warmup_kwargs = dict(
                    max_iterations=20, damping=0.01,
                    pos_threshold=0.01,
                    attempts_per_pose=warmup_attempts,
                )

                t2 = time.time()
                solver(dummy_pos, dummy_rot,
                       initial_angles=dummy_angles,
                       rotation_mask=True, **warmup_kwargs)
                t3 = time.time()
                print(f"[Batch IK] JIT warmup 1/2 "
                      f"({(t3 - t2) * 1000:.0f}ms)")

                solver(dummy_pos, dummy_rot,
                       initial_angles=dummy_angles,
                       rotation_mask=False, **warmup_kwargs)
                t4 = time.time()
                print(f"[Batch IK] JIT warmup 2/2 "
                      f"({(t4 - t3) * 1000:.0f}ms)")
                print(f"[Batch IK] Solver ready for {group_name} "
                      f"(total: {(t4 - t0) * 1000:.0f}ms)")

                with self._ik_lock:
                    if robot_id not in self._batch_ik_solvers:
                        self._batch_ik_solvers[robot_id] = {}
                    self._batch_ik_solvers[robot_id][group_name] = solver
                    self._solver_creating_keys.discard(solver_key)
            except Exception as e:
                print(f"[Batch IK] Failed to create solver: {e}")
                with self._ik_lock:
                    self._solver_creating_keys.discard(solver_key)

        thread = threading.Thread(
            target=_create_solver_background, daemon=True)
        thread.start()
        return None

    def _solve_ik_batch(self, robot_id: int, group_name: str,
                        target_pos: np.ndarray, target_rot: np.ndarray):
        """Solve IK using JAX batch solver with random initial configurations.

        Parameters
        ----------
        robot_id : int
            Robot model ID.
        group_name : str
            Name of the IK group.
        target_pos : numpy.ndarray
            Target position (3,).
        target_rot : numpy.ndarray
            Target rotation matrix (3, 3).

        Returns
        -------
        numpy.ndarray or False
            Joint angles if successful, False otherwise.
        """
        if self._batch_ik_samples is None:
            return False

        target = self._get_ik_target(robot_id, group_name)
        if target is None:
            return False

        link_list = target['link_list']
        current_angles = np.array(
            [link.joint.joint_angle() for link in link_list])

        solver = self._get_or_create_solver(
            robot_id, group_name, target_pos, target_rot, current_angles)
        if solver is None:
            # Primary (JAX) solver is still warming up in the background.
            # Use a synchronous NumPy batch solver as an instant stopgap so
            # the gizmo responds from the very first drag.
            solver = self._get_numpy_stopgap_solver(robot_id, group_name)
        if solver is None:
            return False

        attempts = int(self._batch_ik_samples.value)
        rotation_mask = bool(self._ik_constrain_rotation.value)

        try:
            t0 = time.time()
            solutions, success_flags, errors = solver(
                target_pos.reshape(1, 3),
                target_rot.reshape(1, 3, 3),
                initial_angles=current_angles.reshape(1, -1),
                max_iterations=20,
                damping=0.01,
                rotation_mask=rotation_mask,
                pos_threshold=0.01,
                attempts_per_pose=attempts,
                use_current_angles=True,
                select_closest_to_initial=True,
            )
            t1 = time.time()
            solve_ms = (t1 - t0) * 1000
            if solve_ms > 5:
                print(
                    f"[Batch IK] Solve: {solve_ms:.1f}ms, "
                    f"attempts={attempts}, rot_mask={rotation_mask}, "
                    f"err={float(np.asarray(errors)[0]):.4f}")

            best_solution = np.asarray(solutions)[0]
            success = bool(np.asarray(success_flags)[0])
            error = float(np.asarray(errors)[0])

            if success or error < 0.05:
                for i, link in enumerate(link_list):
                    link.joint.joint_angle(float(best_solution[i]))
                return best_solution

        except Exception as e:
            print(f"[Batch IK] Exception: {e}")

        return False

    def _sync_joint_sliders(self, robot_id: int):
        """Sync joint sliders with current robot state."""
        robot_model = self._robot_models.get(robot_id)
        if robot_model is None:
            return

        with self._ik_update_guard():
            for joint_name, slider in self._joint_sliders.items():
                for joint in robot_model.joint_list:
                    if joint.name == joint_name:
                        angle = joint.joint_angle()
                        slider.value = float(np.clip(angle, slider.min, slider.max))
                        break
            for joint in robot_model.joint_list:
                entry = self._multi_dof_sliders.get(joint.name)
                if entry is None or entry[0] is not joint:
                    continue
                for slider, value in zip(entry[1], joint.joint_angle()):
                    slider.value = float(
                        np.clip(value, slider.min, slider.max))

    def _sync_ik_targets(self, robot_id: int, exclude: Optional[str] = None):
        """Sync IK target positions with current end-effector poses."""
        robot_targets = self._ik_targets.get(robot_id)
        if robot_targets is None:
            return

        with self._ik_update_guard():
            for name, target in robot_targets.items():
                if name == exclude:
                    continue
                pos = target['end_coords'].worldpos()
                rot = target['end_coords'].worldrot()
                self._update_handle_pose(target['control'], pos, rot)
                self._update_pose_inputs(target, pos, rot)

    def update_joint_slider_limits(
        self,
        joint_name: str,
        min_value: float,
        max_value: float
    ):
        """Update the min/max limits of a joint slider.

        This is useful for dynamic joint limits where one joint's range
        depends on another joint's angle.

        Parameters
        ----------
        joint_name : str
            Name of the joint whose slider limits should be updated.
        min_value : float
            New minimum value for the slider (in radians).
        max_value : float
            New maximum value for the slider (in radians).
        """
        slider = self._joint_sliders.get(joint_name)
        if slider is None:
            return

        self._updating_slider_limits = True
        try:
            slider.min = float(min_value)
            slider.max = float(max_value)

            current_value = slider.value
            if current_value < min_value:
                slider.value = float(min_value)
            elif current_value > max_value:
                slider.value = float(max_value)
        finally:
            self._updating_slider_limits = False

    def _update_dynamic_joint_limits(self, robot_id: int):
        """Update slider limits for joints with dynamic limit tables.

        Parameters
        ----------
        robot_id : int
            ID of the robot model to update.
        """
        robot_model = self._robot_models.get(robot_id)
        if robot_model is None:
            return

        for joint in robot_model.joint_list:
            if joint.name not in self._joint_sliders:
                continue

            if (hasattr(joint, 'joint_min_max_table')
                    and joint.joint_min_max_table is not None):
                new_min = float(joint.joint_min_max_table_min_angle)
                new_max = float(joint.joint_min_max_table_max_angle)

                self.update_joint_slider_limits(joint.name, new_min, new_max)

                current_angle = joint.joint_angle()
                if current_angle < new_min:
                    joint.joint_angle(new_min)
                elif current_angle > new_max:
                    joint.joint_angle(new_max)

    def _render_ghost_robot(self, robot_model, joint_angles, ghost_id,
                             opacity=0.3, color=(100, 180, 255)):
        """Render a transparent ghost of the robot at given joint angles.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model to ghost-render.
        joint_angles : numpy.ndarray
            Joint angle vector to pose the ghost.
        ghost_id : str
            Unique identifier for this ghost (used in scene names).
        opacity : float
            Transparency of the ghost (0.0 to 1.0).
        color : tuple
            RGB color tuple for the ghost mesh.

        Returns
        -------
        list
            List of viser handles for the ghost meshes.
        """
        handles = []
        with self._preserved_angle_vector(robot_model):
            robot_model.angle_vector(joint_angles)
            for link in robot_model.link_list:
                link.update(force=True)

            for link in robot_model.link_list:
                if isinstance(link, (Axis, PointCloudLink, LineString)):
                    continue
                if isinstance(link, Sphere):
                    link_color = link.visual_mesh.visual.face_colors[0, :3]
                    blended = (
                        np.array(link_color, dtype=float) * 0.3
                        + np.array(color, dtype=float) * 0.7
                    ).astype(np.uint8)
                    handle = self._server.scene.add_icosphere(
                        f"ghost/{ghost_id}/{link.name}",
                        radius=link.radius,
                        position=link.worldpos(),
                        color=tuple(blended),
                        opacity=opacity,
                    )
                    handles.append(handle)
                else:
                    mesh = link.concatenated_visual_mesh
                    if mesh is not None:
                        handle = self._server.scene.add_mesh_simple(
                            f"ghost/{ghost_id}/{link.name}",
                            vertices=np.array(mesh.vertices, dtype=np.float32),
                            faces=np.array(mesh.faces, dtype=np.uint32),
                            color=color,
                            opacity=opacity,
                            wxyz=matrix2quaternion(link.worldrot()),
                            position=link.worldpos(),
                            flat_shading=False,
                        )
                        handles.append(handle)
        return handles

    def _remove_ghost_handles(self, handles):
        """Remove ghost mesh handles from the scene.

        Parameters
        ----------
        handles : list
            List of viser handles to remove.
        """
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    def _add_waypoint(self):
        """Save current robot configuration as a waypoint."""
        if not self._robot_models:
            return
        robot_id = next(iter(self._robot_models))
        robot_model = self._robot_models[robot_id]

        angle_vector = robot_model.angle_vector().copy()

        # Store group-specific joint angles if a planning group is selected
        group_angles = {}
        if self._selected_planning_group and robot_id in self._ik_targets:
            group_name = self._selected_planning_group
            target = self._ik_targets[robot_id].get(group_name)
            if target is not None:
                link_list = target['link_list']
                group_angles[group_name] = np.array(
                    [link.joint.joint_angle() for link in link_list]
                )

        waypoint_idx = len(self._waypoints)
        waypoint = {
            'angle_vector': angle_vector,
            'group_angles': group_angles,
        }
        self._waypoints.append(waypoint)

        # Render ghost for this waypoint
        ghost_handles = self._render_ghost_robot(
            robot_model, angle_vector,
            ghost_id=f"waypoint_{waypoint_idx}",
            opacity=0.25,
            color=(100, 180, 255),
        )
        self._waypoint_ghost_handles.append(ghost_handles)

        # Clear stale planned trajectory since waypoints changed
        self._clear_trajectory_ghosts()
        self._planned_trajectory = None

        # Update GUI status
        self._update_mp_status()

        # Trigger background warmup for the solver
        self._trigger_solver_warmup()

    def _remove_last_waypoint(self):
        """Remove the last saved waypoint."""
        if not self._waypoints:
            return
        self._waypoints.pop()

        if self._waypoint_ghost_handles:
            handles = self._waypoint_ghost_handles.pop()
            self._remove_ghost_handles(handles)

        # Clear stale planned trajectory since waypoints changed
        self._clear_trajectory_ghosts()
        self._planned_trajectory = None

        self._update_mp_status()

    def _clear_waypoints(self):
        """Remove all saved waypoints."""
        self._waypoints.clear()

        for handles in self._waypoint_ghost_handles:
            self._remove_ghost_handles(handles)
        self._waypoint_ghost_handles.clear()

        # Also clear any planned trajectory visualization
        self._clear_trajectory_ghosts()
        self._planned_trajectory = None

        self._update_mp_status()

    def _clear_trajectory_ghosts(self):
        """Remove trajectory ghost visualizations."""
        for handles in self._trajectory_ghost_handles:
            self._remove_ghost_handles(handles)
        self._trajectory_ghost_handles.clear()

    def _update_mp_status(self):
        """Update the motion planning status display."""
        if not hasattr(self, '_mp_status_text'):
            return
        n = len(self._waypoints)
        if self._is_planning:
            self._mp_status_text.content = "*Planning...*"
        elif self._is_animating:
            self._mp_status_text.content = "*Animating...*"
        elif self._planned_trajectory is not None:
            n_steps = len(self._planned_trajectory)
            self._mp_status_text.content = (
                f"**{n} waypoints** | Trajectory: {n_steps} steps"
            )
        else:
            self._mp_status_text.content = f"**{n} waypoints**"

    def _setup_obstacles_gui(self):
        """Set up GUI controls for obstacle management."""
        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder

        self._obstacles_folder = self._server.gui.add_folder(
            "Obstacles", expand_by_default=True
        )

        with self._obstacles_folder:
            # Obstacle type dropdown
            self._obstacle_type_dropdown = self._server.gui.add_dropdown(
                "Type",
                options=["Sphere", "Box", "Cylinder"],
                initial_value="Sphere",
            )

            # Parameter inputs - will show/hide based on type
            # Sphere parameters
            self._obs_radius = self._server.gui.add_number(
                "Radius [m]", initial_value=0.1, step=0.01, min=0.01
            )

            # Box parameters (initially hidden)
            self._obs_size_x = self._server.gui.add_number(
                "Size X [m]", initial_value=0.1, step=0.01, min=0.01
            )
            self._obs_size_y = self._server.gui.add_number(
                "Size Y [m]", initial_value=0.1, step=0.01, min=0.01
            )
            self._obs_size_z = self._server.gui.add_number(
                "Size Z [m]", initial_value=0.1, step=0.01, min=0.01
            )

            # Cylinder parameters
            self._obs_height = self._server.gui.add_number(
                "Height [m]", initial_value=0.2, step=0.01, min=0.01
            )

            # Position inputs
            with self._server.gui.add_folder("Position", expand_by_default=False):
                self._obs_pos_x = self._server.gui.add_number(
                    "X [m]", initial_value=0.5, step=0.05
                )
                self._obs_pos_y = self._server.gui.add_number(
                    "Y [m]", initial_value=0.0, step=0.05
                )
                self._obs_pos_z = self._server.gui.add_number(
                    "Z [m]", initial_value=0.5, step=0.05
                )

            # Color picker
            self._obs_color = self._server.gui.add_rgb(
                "Color", initial_value=(100, 150, 200)
            )

            # Add/Delete buttons
            add_obs_btn = self._server.gui.add_button("Add Obstacle")
            delete_obs_btn = self._server.gui.add_button("Delete Selected")

            # Obstacle list dropdown (for selection)
            self._obstacle_list_dropdown = self._server.gui.add_dropdown(
                "Select Obstacle",
                options=["(none)"],
                initial_value="(none)",
            )

            # Collision visualization toggle
            self._collision_viz_checkbox = self._server.gui.add_checkbox(
                "Show Collisions", initial_value=False
            )
            self._collision_threshold = self._server.gui.add_number(
                "Threshold [m]", initial_value=0.02, step=0.005, min=0.0
            )

        # Update visibility based on type
        def update_param_visibility(_):
            obs_type = self._obstacle_type_dropdown.value
            # Radius: Sphere, Cylinder
            self._obs_radius.visible = obs_type in ["Sphere", "Cylinder"]
            # Box sizes: Box only
            self._obs_size_x.visible = obs_type == "Box"
            self._obs_size_y.visible = obs_type == "Box"
            self._obs_size_z.visible = obs_type == "Box"
            # Height: Cylinder only
            self._obs_height.visible = obs_type == "Cylinder"

        self._obstacle_type_dropdown.on_update(update_param_visibility)
        # Initialize visibility
        update_param_visibility(None)

        # Add obstacle button callback
        def on_add_obstacle(_):
            obs_type = self._obstacle_type_dropdown.value
            pos = [
                self._obs_pos_x.value,
                self._obs_pos_y.value,
                self._obs_pos_z.value,
            ]
            color = list(self._obs_color.value)

            self._obstacle_counter += 1
            name = f"{obs_type}_{self._obstacle_counter}"

            if obs_type == "Sphere":
                obstacle = Sphere(
                    radius=self._obs_radius.value,
                    pos=pos,
                    color=color,
                    name=name,
                )
            elif obs_type == "Box":
                obstacle = Box(
                    extents=[
                        self._obs_size_x.value,
                        self._obs_size_y.value,
                        self._obs_size_z.value,
                    ],
                    pos=pos,
                    face_colors=color + [255],
                    name=name,
                )
            elif obs_type == "Cylinder":
                obstacle = Cylinder(
                    radius=self._obs_radius.value,
                    height=self._obs_height.value,
                    pos=pos,
                    color=color,
                    name=name,
                )
            else:
                return

            # Add to viewer
            self.add(obstacle)

            # Store obstacle reference
            link_id = str(id(obstacle))
            self._managed_obstacles[name] = {
                'link': obstacle,
                'link_id': link_id,
                'type': obs_type,
            }

            # Update dropdown
            self._update_obstacle_list_dropdown()

            # Select the newly added obstacle
            self._obstacle_list_dropdown.value = name
            self._select_obstacle(name)

        add_obs_btn.on_click(on_add_obstacle)

        # Delete obstacle button callback
        def on_delete_obstacle(_):
            if self._selected_obstacle is None:
                return
            name = self._selected_obstacle
            if name not in self._managed_obstacles:
                return

            obstacle_info = self._managed_obstacles[name]
            link = obstacle_info['link']

            # Remove transform control if exists
            self._remove_obstacle_transform_control()

            # Delete from viewer
            self.delete(link)

            # Remove from managed obstacles
            del self._managed_obstacles[name]
            self._selected_obstacle = None

            # Update dropdown
            self._update_obstacle_list_dropdown()

        delete_obs_btn.on_click(on_delete_obstacle)

        # Obstacle selection callback
        def on_obstacle_selected(_):
            selected = self._obstacle_list_dropdown.value
            if selected == "(none)":
                self._remove_obstacle_transform_control()
                self._selected_obstacle = None
            else:
                self._select_obstacle(selected)

        self._obstacle_list_dropdown.on_update(on_obstacle_selected)

        # Collision visualization callbacks
        def on_collision_viz_change(_):
            enabled = self._collision_viz_checkbox.value
            threshold = self._collision_threshold.value
            self.enable_collision_visualization(enabled, threshold)

        self._collision_viz_checkbox.on_update(on_collision_viz_change)
        self._collision_threshold.on_update(on_collision_viz_change)

    def _update_obstacle_list_dropdown(self):
        """Update the obstacle list dropdown with current obstacles."""
        options = ["(none)"] + list(self._managed_obstacles.keys())
        self._obstacle_list_dropdown.options = options
        if self._selected_obstacle not in self._managed_obstacles:
            self._obstacle_list_dropdown.value = "(none)"
            self._selected_obstacle = None

    def _select_obstacle(self, name):
        """Select an obstacle and add transform control."""
        if name not in self._managed_obstacles:
            return

        # Remove previous transform control
        self._remove_obstacle_transform_control()

        self._selected_obstacle = name
        obstacle_info = self._managed_obstacles[name]
        link = obstacle_info['link']

        # Add transform control
        pos = link.worldpos()
        rot = link.worldrot()

        # Leading slash is required: viser registers the drag handler under
        # the passed name but normalizes the node name to "/<name>", which is
        # what the browser sends drag updates as. Without the slash the
        # handler never fires (see the note in _setup_ik_controls).
        self._obstacle_transform_control = self._server.scene.add_transform_controls(
            f"/obstacle_control/{name}",
            scale=0.15,
            position=pos,
            wxyz=matrix2quaternion(rot),
        )

        # Callback for when transform control is moved
        def on_transform_update(control):
            if self._selected_obstacle != name:
                return
            if name not in self._managed_obstacles:
                return

            # Get new position and rotation from control
            new_pos = np.array(control.position)
            new_rot = vtf.SO3(control.wxyz).as_matrix()

            # Update obstacle position
            link.newcoords(Coordinates(pos=new_pos, rot=new_rot))

            # Redraw to update visualization
            self.redraw()

        self._obstacle_transform_control.on_update(
            lambda _: on_transform_update(self._obstacle_transform_control)
        )

    def _remove_obstacle_transform_control(self):
        """Remove the current obstacle transform control."""
        if self._obstacle_transform_control is not None:
            try:
                self._obstacle_transform_control.remove()
            except Exception:
                pass
            self._obstacle_transform_control = None

    def _setup_motion_planning_gui(self):
        """Set up GUI controls for motion planning."""
        self._mp_folder = self._server.gui.add_folder(
            "Motion Planning", expand_by_default=True
        )

        with self._mp_folder:
            # Planning Group dropdown (populated later when robot is added)
            self._mp_group_dropdown = self._server.gui.add_dropdown(
                "Planning Group",
                options=["(none)"],
                initial_value="(none)",
            )

            def on_group_change(_):
                val = self._mp_group_dropdown.value
                self._selected_planning_group = None if val == "(none)" else val

            self._mp_group_dropdown.on_update(on_group_change)

            # Waypoints subfolder
            with self._server.gui.add_folder(
                "Waypoints", expand_by_default=True
            ):
                add_wp_btn = self._server.gui.add_button("Add Waypoint")
                add_wp_btn.on_click(lambda _: self._add_waypoint())

                remove_wp_btn = self._server.gui.add_button("Remove Last Waypoint")
                remove_wp_btn.on_click(lambda _: self._remove_last_waypoint())

                clear_wp_btn = self._server.gui.add_button("Clear All Waypoints")
                clear_wp_btn.on_click(lambda _: self._clear_waypoints())

            # Planning Parameters subfolder (collapsed)
            with self._server.gui.add_folder(
                "Planning Parameters", expand_by_default=False
            ):
                self._mp_n_points = self._server.gui.add_slider(
                    "Interpolation Points",
                    min=5, max=50, step=1, initial_value=15,
                )

                @self._mp_n_points.on_update
                def _on_n_points_change(_):
                    self._warmup_config_hash = None
                    self._trigger_solver_warmup()

                self._mp_smoothness_weight = self._server.gui.add_number(
                    "Smoothness Weight",
                    initial_value=1.0, step=0.1,
                )
                self._mp_collision_weight = self._server.gui.add_number(
                    "Collision Weight",
                    initial_value=100.0, step=10.0,
                )
                self._mp_activation_dist = self._server.gui.add_number(
                    "Activation Distance [m]",
                    initial_value=0.1, step=0.01, min=0.01,
                )
                self._mp_max_iterations = self._server.gui.add_slider(
                    "Max Iterations",
                    min=10, max=500, step=10, initial_value=100,
                )
                self._mp_solver_dropdown = self._server.gui.add_dropdown(
                    "Solver",
                    options=["augmented_lagrangian", "jaxls", "gradient_descent", "scipy"],
                    initial_value="augmented_lagrangian",
                )

                @self._mp_solver_dropdown.on_update
                def _on_solver_change(_):
                    # Invalidate warmup cache when solver changes
                    self._warmup_config_hash = None
                    self._cached_mp_solver = None
                    self._cached_mp_solver_type = None
                    # Trigger warmup for compatible solvers
                    self._trigger_solver_warmup()

                self._mp_self_collision = self._server.gui.add_checkbox(
                    "Self-Collision", initial_value=True,
                )

                @self._mp_self_collision.on_update
                def _on_self_collision_change(_):
                    self._warmup_config_hash = None
                    self._trigger_solver_warmup()

                self._mp_cartesian_interp = self._server.gui.add_checkbox(
                    "Cartesian Interpolation", initial_value=False,
                )

                @self._mp_cartesian_interp.on_update
                def _on_cartesian_change(_):
                    self._warmup_config_hash = None
                    self._trigger_solver_warmup()

                self._mp_cartesian_weight = self._server.gui.add_number(
                    "Cartesian Path Weight",
                    initial_value=1000.0, step=100.0,
                )
                self._mp_posture_reg = self._server.gui.add_checkbox(
                    "Posture Regularization", initial_value=False,
                )
                self._mp_posture_weight = self._server.gui.add_number(
                    "Posture Weight",
                    initial_value=0.1, step=0.01,
                )
                self._mp_task_space_wp = self._server.gui.add_checkbox(
                    "Task-Space Waypoints", initial_value=False,
                )

                @self._mp_task_space_wp.on_update
                def _on_task_space_wp_change(_):
                    self._warmup_config_hash = None
                    self._trigger_solver_warmup()

                self._mp_ee_wp_pos_weight = self._server.gui.add_number(
                    "EE Waypoint Pos Weight",
                    initial_value=100.0, step=10.0,
                )
                self._mp_ee_wp_rot_weight = self._server.gui.add_number(
                    "EE Waypoint Rot Weight",
                    initial_value=10.0, step=1.0,
                )

            # Plan button
            plan_btn = self._server.gui.add_button("Plan Trajectory")
            plan_btn.on_click(lambda _: self._start_planning())

            # Status display
            self._mp_status_text = self._server.gui.add_markdown(
                "**0 waypoints**"
            )

            # Animation subfolder
            with self._server.gui.add_folder(
                "Animation", expand_by_default=True
            ):
                self._mp_play_btn = self._server.gui.add_button("Play")
                self._mp_play_btn.on_click(lambda _: self._toggle_animation())

                self._mp_speed = self._server.gui.add_slider(
                    "Speed", min=0.1, max=5.0, step=0.1, initial_value=1.0,
                )

                self._mp_progress = self._server.gui.add_slider(
                    "Progress", min=0.0, max=1.0, step=0.001, initial_value=0.0,
                )
                self._mp_progress.on_update(lambda _: self._scrub_trajectory())

                self._mp_show_trajectory = self._server.gui.add_checkbox(
                    "Show Trajectory", initial_value=True,
                )
                self._mp_show_trajectory.on_update(
                    lambda _: self._toggle_trajectory_visibility()
                )

    def _add_joint_sliders(self, robot_model: RobotModel):
        """Add GUI sliders for each joint in the robot model."""
        robot_id = id(robot_model)
        robot_name = getattr(robot_model, 'name', None) or f"robot_{robot_id}"

        # Collect mimic joints (joints that follow other joints)
        mimic_joints = set()
        for joint in robot_model.joint_list:
            for hook in joint._hooks:
                if isinstance(hook, _MimicJointHook):
                    mimic_joints.add(hook.other_joint)

        # Group joints by prefix (e.g., "little_module1" from "little_module1_joint1")
        joint_groups = {}
        for joint in robot_model.joint_list:
            if isinstance(joint, FixedJoint):
                continue
            if joint in mimic_joints:
                continue

            # Extract group name (everything before last underscore + identifier)
            name_parts = joint.name.rsplit('_', 1)
            if len(name_parts) == 2:
                group_name = name_parts[0]
                short_name = name_parts[1]
            else:
                group_name = "joints"
                short_name = joint.name

            if group_name not in joint_groups:
                joint_groups[group_name] = []
            joint_groups[group_name].append((joint, short_name))

        # Create folders for each group inside Joint Angles folder
        with self._joint_angles_folder:
            for group_name, joints in joint_groups.items():
                folder_name = f"{robot_name}/{group_name}"
                with self._server.gui.add_folder(
                    folder_name,
                    expand_by_default=True,
                ) as folder:
                    self._joint_folders[folder_name] = folder

                    for joint, short_name in joints:
                        if isinstance(joint, MultiDoFJoint):
                            self._add_multi_dof_sliders(
                                joint, short_name, robot_id)
                            continue
                        min_angle = joint.min_angle
                        max_angle = joint.max_angle

                        current_angle = joint.joint_angle()

                        # Handle infinite limits (continuous joints)
                        if np.isinf(min_angle) or np.isinf(max_angle):
                            # For continuous joints, set range centered on current angle
                            min_angle = current_angle - 2 * np.pi
                            max_angle = current_angle + 2 * np.pi
                        else:
                            # Clamp current angle to valid range
                            current_angle = np.clip(current_angle, min_angle, max_angle)

                        slider = self._server.gui.add_slider(
                            short_name,
                            min=float(min_angle),
                            max=float(max_angle),
                            step=0.01,
                            initial_value=float(current_angle),
                        )

                        def make_callback(j, rid):
                            def callback(_):
                                if self._updating_from_ik:
                                    return
                                if self._updating_slider_limits:
                                    return
                                j.joint_angle(self._joint_sliders[j.name].value)
                                self.redraw()
                                self._sync_ik_targets(rid)
                                self._update_all_manipulability_ellipses(rid)
                                self._update_dynamic_joint_limits(rid)
                            return callback

                        slider.on_update(make_callback(joint, robot_id))
                        self._joint_sliders[joint.name] = slider
                        self._original_joint_limits[joint.name] = (
                            float(joint.min_angle),
                            float(joint.max_angle),
                        )

        # Add joint angle export feature
        self._add_joint_angle_export(robot_model)

    def _add_multi_dof_sliders(self, joint, short_name, robot_id):
        """One slider per degree of freedom of a planar / floating joint.

        They sit in a folder named after the joint and are labelled by
        index into the joint value (``[0]``, ``[1]``, ...), in the layout
        the joint documents.
        """
        values = np.asarray(joint.joint_angle(), dtype=np.float64)
        lower = np.broadcast_to(
            np.asarray(joint.min_angle, dtype=np.float64), values.shape)
        upper = np.broadcast_to(
            np.asarray(joint.max_angle, dtype=np.float64), values.shape)
        sliders = []
        with self._server.gui.add_folder(short_name, expand_by_default=False):
            for k, (kind, _) in enumerate(joint.motion_axes()):
                if np.isfinite(lower[k]) and np.isfinite(upper[k]):
                    lo, hi = lower[k], upper[k]
                    value = np.clip(values[k], lo, hi)
                else:
                    half = (_UNLIMITED_TRANSLATION_RANGE if kind == 'linear'
                            else _UNLIMITED_ROTATION_RANGE)
                    value = values[k]
                    lo, hi = value - half, value + half
                sliders.append(self._server.gui.add_slider(
                    '[{}]'.format(k), min=float(lo), max=float(hi),
                    step=0.01, initial_value=float(value)))

        def callback(_):
            if self._updating_from_ik or self._updating_slider_limits:
                return
            joint.joint_angle([s.value for s in sliders])
            self.redraw()
            self._sync_ik_targets(robot_id)
            self._update_all_manipulability_ellipses(robot_id)
            self._update_dynamic_joint_limits(robot_id)

        for slider in sliders:
            slider.on_update(callback)
        self._multi_dof_sliders[joint.name] = (joint, sliders)

    def _add_joint_angle_export(self, robot_model: RobotModel):
        """Add GUI for exporting joint angles as Python code."""
        # Only initialize export GUI once
        if hasattr(self, '_export_initialized'):
            return
        self._export_initialized = True

        with self._export_folder:
            # Prefix input field
            self._export_prefix = self._server.gui.add_text(
                "Variable prefix",
                initial_value="robot_model.",
            )

            # Generate code button
            generate_button = self._server.gui.add_button("Generate Code")

            # Text area for generated code (initially empty)
            self._export_code_text = self._server.gui.add_text(
                "Code",
                initial_value="",
                multiline=True,
            )

        def generate_code_callback(_):
            prefix = self._export_prefix.value
            lines = []
            # Generate code for all robot models
            for robot_model in self._robot_models.values():
                for joint in robot_model.joint_list:
                    if isinstance(joint, FixedJoint):
                        continue
                    if joint.name in self._multi_dof_sliders:
                        values = ', '.join(
                            '{:.6f}'.format(v) for v in joint.joint_angle())
                        lines.append(
                            f"{prefix}{joint.name}.joint_angle([{values}])")
                        continue
                    if joint.name not in self._joint_sliders:
                        continue
                    angle = joint.joint_angle()
                    # Format angle nicely
                    angle_deg = np.rad2deg(angle)
                    # Use np.deg2rad for cleaner code if angle is a nice degree value
                    if abs(angle_deg - round(angle_deg)) < 0.01:
                        angle_deg_int = int(round(angle_deg))
                        if angle_deg_int == 0:
                            angle_str = "0"
                        else:
                            angle_str = f"np.deg2rad({angle_deg_int})"
                    else:
                        angle_str = f"{angle:.6f}"
                    lines.append(f"{prefix}{joint.name}.joint_angle({angle_str})")
            self._export_code_text.value = "\n".join(lines)

        generate_button.on_click(generate_code_callback)

    def _detect_world_obstacles(self):
        """Detect world obstacles from objects added to the viewer.

        Uses sphere decomposition for Box and Cylinder to provide
        better collision avoidance than single bounding spheres.

        Returns
        -------
        list
            List of obstacle dicts with 'type', 'center', 'radius'.
        """
        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder

        obstacles = []
        # Track robot model link IDs so we skip them
        robot_link_ids = set()
        for robot_model in self._robot_models.values():
            for link in robot_model.link_list:
                robot_link_ids.add(str(id(link)))

        for link_id, link in self._linkid_to_link.items():
            if link_id in robot_link_ids:
                continue
            if isinstance(link, Sphere):
                obstacles.append({
                    'type': 'sphere',
                    'center': link.worldpos().tolist(),
                    'radius': float(link.radius),
                })
            elif isinstance(link, Box):
                # Sphere decomposition for Box
                # Use smaller spheres at corners and center for better coverage
                half_extents = np.array(link.extents) / 2
                world_pos = link.worldpos()
                world_rot = link.worldrot()

                # Sphere radius: use smallest half-extent
                sphere_radius = float(np.min(half_extents))

                # Generate sphere centers at strategic points
                # Center sphere
                obstacles.append({
                    'type': 'sphere',
                    'center': world_pos.tolist(),
                    'radius': sphere_radius,
                })

                # Spheres along each axis (6 spheres on faces)
                for axis in range(3):
                    for sign in [-1, 1]:
                        local_offset = np.zeros(3)
                        local_offset[axis] = sign * (
                            half_extents[axis] - sphere_radius * 0.5)
                        world_offset = world_rot @ local_offset
                        center = world_pos + world_offset
                        obstacles.append({
                            'type': 'sphere',
                            'center': center.tolist(),
                            'radius': sphere_radius,
                        })

            elif isinstance(link, Cylinder):
                # Sphere decomposition for Cylinder
                # Place spheres along the cylinder axis
                half_h = link.height / 2
                cyl_radius = link.radius
                world_pos = link.worldpos()
                world_rot = link.worldrot()

                # Use cylinder radius as sphere radius
                sphere_radius = float(cyl_radius)

                # Number of spheres along height
                n_spheres = max(2, int(np.ceil(link.height / cyl_radius)))

                for i in range(n_spheres):
                    # Position along Z axis (cylinder axis)
                    t = -half_h + (i + 0.5) * link.height / n_spheres
                    local_offset = np.array([0.0, 0.0, t])
                    world_offset = world_rot @ local_offset
                    center = world_pos + world_offset
                    obstacles.append({
                        'type': 'sphere',
                        'center': center.tolist(),
                        'radius': sphere_radius,
                    })

        return obstacles

    def _build_collision_spheres_cache(self, n_spheres_per_link=3):
        """Build cache of collision spheres in local coordinates.

        Parameters
        ----------
        n_spheres_per_link : int
            Number of spheres to use per link for capsule approximation.
        """
        try:
            import trimesh
        except ImportError:
            trimesh = None

        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder

        cache = []

        for robot_model in self._robot_models.values():
            for link in robot_model.link_list:
                link_id = str(id(link))
                if link_id not in self._linkid_to_link:
                    continue

                # Get collision mesh or primitive shape
                if isinstance(link, Sphere):
                    cache.append({
                        'link': link,
                        'local_centers': [np.zeros(3)],
                        'radii': [float(link.radius)],
                    })
                elif isinstance(link, Box):
                    half_extents = np.array(link.extents) / 2
                    radius = float(np.min(half_extents))
                    cache.append({
                        'link': link,
                        'local_centers': [np.zeros(3)],
                        'radii': [radius],
                    })
                elif isinstance(link, Cylinder):
                    cache.append({
                        'link': link,
                        'local_centers': [np.zeros(3)],
                        'radii': [float(link.radius)],
                    })
                else:
                    mesh = getattr(link, 'collision_mesh', None)
                    if mesh is None:
                        mesh = getattr(link, 'concatenated_visual_mesh', None)

                    if trimesh is not None and mesh is not None:
                        if isinstance(mesh, trimesh.Trimesh) and not mesh.is_empty:
                            try:
                                result = trimesh.bounds.minimum_cylinder(mesh)
                                height = result['height']
                                radius = result['radius']
                                transform = result['transform']

                                local_centers = []
                                radii = []
                                t_values = np.linspace(
                                    -0.5, 0.5, n_spheres_per_link)
                                for t in t_values:
                                    local_pos = np.array([0, 0, t * height])
                                    mesh_pos = (transform[:3, :3] @ local_pos
                                                + transform[:3, 3])
                                    local_centers.append(mesh_pos)
                                    radii.append(float(radius))

                                cache.append({
                                    'link': link,
                                    'local_centers': local_centers,
                                    'radii': radii,
                                })
                                continue
                            except Exception:
                                pass

                    if mesh is not None:
                        cache.append({
                            'link': link,
                            'local_centers': [np.zeros(3)],
                            'radii': [0.03],
                        })

        self._collision_spheres_cache = cache

    def _get_robot_collision_spheres(self):
        """Get collision sphere positions and radii for all robot links.

        Uses cached local coordinates and transforms to world coordinates.

        Returns
        -------
        list of dict
            List of dicts with 'center' (3,) and 'radius' (float).
        """
        # Build cache if not exists
        if self._collision_spheres_cache is None:
            self._build_collision_spheres_cache()

        spheres = []
        for entry in self._collision_spheres_cache:
            link = entry['link']
            world_rot = link.worldrot()
            world_pos = link.worldpos()

            for local_center, radius in zip(
                entry['local_centers'], entry['radii']
            ):
                world_center = world_rot @ local_center + world_pos
                spheres.append({
                    'center': world_center,
                    'radius': radius,
                })

        return spheres

    def _check_obstacle_collisions(self):
        """Check collisions between robot and obstacles.

        Returns
        -------
        dict
            Mapping from obstacle link_id to collision status (bool).
        """
        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder
        from skrobot.planner.trajectory_optimization.collision import point_to_box_distance
        from skrobot.planner.trajectory_optimization.collision import point_to_cylinder_distance
        from skrobot.planner.trajectory_optimization.collision import point_to_sphere_distance

        collision_states = {}
        robot_spheres = self._get_robot_collision_spheres()

        if not robot_spheres:
            return collision_states

        # Check each obstacle
        for link_id in self._obstacle_link_ids:
            if link_id not in self._linkid_to_link:
                continue
            link = self._linkid_to_link[link_id]
            is_colliding = False

            # Check distance based on obstacle type
            for robot_sphere in robot_spheres:
                robot_center = robot_sphere['center']
                robot_radius = robot_sphere['radius']

                if isinstance(link, Sphere):
                    dist = point_to_sphere_distance(
                        robot_center, link.worldpos(), link.radius)
                    margin = dist - robot_radius

                elif isinstance(link, Box):
                    dist = point_to_box_distance(
                        robot_center,
                        link.worldpos(),
                        link.worldrot(),
                        np.array(link.extents) / 2,
                    )
                    margin = dist - robot_radius

                elif isinstance(link, Cylinder):
                    dist = point_to_cylinder_distance(
                        robot_center,
                        link.worldpos(),
                        link.worldrot(),
                        link.radius,
                        link.height / 2,
                    )
                    margin = dist - robot_radius
                else:
                    continue

                if margin < self._collision_distance_threshold:
                    is_colliding = True
                    break

            collision_states[link_id] = is_colliding

        return collision_states

    def _update_obstacle_colors(self, collision_states):
        """Update obstacle colors based on collision states.

        Parameters
        ----------
        collision_states : dict
            Mapping from obstacle link_id to collision status (bool).
        """
        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder

        for link_id, is_colliding in collision_states.items():
            # Check if state changed
            prev_state = self._obstacle_collision_state.get(link_id, False)
            if is_colliding == prev_state:
                continue

            self._obstacle_collision_state[link_id] = is_colliding

            if link_id not in self._linkid_to_link:
                continue
            if link_id not in self._linkid_to_handle:
                continue

            link = self._linkid_to_link[link_id]
            old_handle = self._linkid_to_handle[link_id]

            # Remove old handle
            try:
                old_handle.remove()
            except Exception:
                pass

            # Determine color
            if is_colliding:
                color = (255, 50, 50)  # Red for collision
                opacity = 0.8
            else:
                # Restore original color
                color = self._obstacle_original_colors.get(
                    link_id, (100, 100, 100))
                opacity = 0.6

            # Recreate handle with new color
            new_handle = None
            if isinstance(link, Sphere):
                new_handle = self._server.scene.add_icosphere(
                    link.name,
                    radius=link.radius,
                    position=link.worldpos(),
                    color=color,
                    opacity=opacity,
                )
            elif isinstance(link, Box):
                # For Box, we need to recreate as mesh
                mesh = link.concatenated_visual_mesh
                if mesh is not None:
                    new_handle = self._server.scene.add_mesh_simple(
                        link.name,
                        vertices=np.array(mesh.vertices, dtype=np.float32),
                        faces=np.array(mesh.faces, dtype=np.uint32),
                        color=color,
                        opacity=opacity,
                        wxyz=matrix2quaternion(link.worldrot()),
                        position=link.worldpos(),
                        flat_shading=False,
                    )
            elif isinstance(link, Cylinder):
                mesh = link.concatenated_visual_mesh
                if mesh is not None:
                    new_handle = self._server.scene.add_mesh_simple(
                        link.name,
                        vertices=np.array(mesh.vertices, dtype=np.float32),
                        faces=np.array(mesh.faces, dtype=np.uint32),
                        color=color,
                        opacity=opacity,
                        wxyz=matrix2quaternion(link.worldrot()),
                        position=link.worldpos(),
                        flat_shading=False,
                    )

            if new_handle is not None:
                self._linkid_to_handle[link_id] = new_handle

    def enable_collision_visualization(self, enabled=True, threshold=0.02):
        """Enable or disable collision visualization.

        When enabled, obstacles will turn red when in collision with the robot.

        Parameters
        ----------
        enabled : bool
            Whether to enable collision visualization.
        threshold : float
            Distance threshold for collision detection in meters.
        """
        self._collision_check_enabled = enabled
        self._collision_distance_threshold = threshold

        if not enabled:
            # Reset all obstacles to original colors
            for link_id in self._obstacle_link_ids:
                if self._obstacle_collision_state.get(link_id, False):
                    self._obstacle_collision_state[link_id] = False
            # Force color update
            collision_states = {
                lid: False for lid in self._obstacle_link_ids
            }
            self._update_obstacle_colors(collision_states)
        else:
            # Pre-build collision spheres cache for fast subsequent checks
            if self._collision_spheres_cache is None:
                self._build_collision_spheres_cache()
            # Immediately check and update collision colors
            if self._obstacle_link_ids:
                collision_states = self._check_obstacle_collisions()
                self._update_obstacle_colors(collision_states)

    def _build_cartesian_initial_trajectory(
        self, robot_model, link_list, move_target,
        waypoint_angles, n_segments, points_per_seg,
    ):
        """Build initial trajectory via Cartesian interpolation + batch IK.

        Interpolates end-effector poses linearly in Cartesian space (lerp for
        position, slerp for orientation), then solves IK for each interpolated
        pose using batch_inverse_kinematics.

        Parameters
        ----------
        robot_model : RobotModel
            Robot model.
        link_list : list
            Links in the kinematic chain.
        move_target : CascadedCoords
            End-effector coordinates.
        waypoint_angles : list of ndarray
            Group joint angles at each waypoint.
        n_segments : int
            Number of segments between waypoints.
        points_per_seg : int
            Number of interpolation points per segment.

        Returns
        -------
        initial_traj : ndarray
            Initial trajectory (total_points, n_joints).
        target_ee_positions : ndarray
            Target EE positions (total_points, 3) for Cartesian path cost.
        target_ee_rotations : ndarray
            Target EE rotation matrices (total_points, 3, 3) for Cartesian
            path cost.
        """
        from skrobot.coordinates import Coordinates
        from skrobot.coordinates.base import slerp_coordinates

        with self._preserved_angle_vector(robot_model, update_links=False):
            # Compute end-effector pose at each waypoint
            wp_coords = []
            for i, angles in enumerate(waypoint_angles):
                for link, angle in zip(link_list, angles):
                    link.joint.joint_angle(angle)
                pos = move_target.worldpos().copy()
                rot = move_target.worldrot().copy()
                wp_coords.append(Coordinates(pos=pos, rot=rot))

            # Build interpolated Cartesian poses for all segments
            all_target_coords = []
            all_target_positions = []
            all_target_rotations = []
            all_initial_group_angles = []
            for seg_idx in range(n_segments):
                c_start = wp_coords[seg_idx]
                c_end = wp_coords[seg_idx + 1]
                ga_start = waypoint_angles[seg_idx]
                ga_end = waypoint_angles[seg_idx + 1]
                for j in range(points_per_seg):
                    if seg_idx > 0 and j == 0:
                        continue
                    t = j / max(points_per_seg - 1, 1)
                    interp_c = slerp_coordinates(c_start, c_end, t)
                    all_target_coords.append(interp_c)
                    all_target_positions.append(interp_c.worldpos().copy())
                    all_target_rotations.append(interp_c.worldrot().copy())
                    all_initial_group_angles.append(
                        ga_start + t * (ga_end - ga_start)
                    )

            target_ee_positions = np.array(all_target_positions)
            target_ee_rotations = np.array(all_target_rotations)

            # Solve IK for all interpolated poses at once
            initial_angles_array = np.array(all_initial_group_angles)
            solutions, success_flags, _ = robot_model.batch_inverse_kinematics(
                all_target_coords,
                move_target=move_target,
                link_list=link_list,
                initial_angles=initial_angles_array,
                stop=50,
                thre=0.005,
                rthre=np.deg2rad(5.0),
                attempts_per_pose=1,
            )

            # Extract group joint angles from solutions
            n_joints = len(link_list)
            total_points = len(all_target_coords)
            initial_traj = np.zeros((total_points, n_joints))
            joint_indices = [
                robot_model.angle_vector_index(link.joint)
                for link in link_list
            ]
            for i, (sol, success) in enumerate(
                zip(solutions, success_flags)
            ):
                if success:
                    initial_traj[i] = sol[joint_indices]
                else:
                    initial_traj[i] = all_initial_group_angles[i]

            # Force start/end to exact waypoint angles so that the
            # solver cache key is deterministic across repeated plans.
            initial_traj[0] = waypoint_angles[0]
            initial_traj[-1] = waypoint_angles[-1]

        return initial_traj, target_ee_positions, target_ee_rotations

    def _get_warmup_config_hash(self):
        """Generate a hash of current planning configuration for warmup."""
        if not hasattr(self, '_mp_solver_dropdown'):
            return None

        config = (
            len(self._waypoints),
            self._selected_planning_group,
            self._mp_solver_dropdown.value if hasattr(self, '_mp_solver_dropdown') else None,
            int(self._mp_n_points.value) if hasattr(self, '_mp_n_points') else 10,
            self._mp_self_collision.value if hasattr(self, '_mp_self_collision') else False,
            self._mp_cartesian_interp.value if hasattr(self, '_mp_cartesian_interp') else False,
            self._mp_task_space_wp.value if hasattr(self, '_mp_task_space_wp') else False,
            bool(self._obstacle_link_ids),
        )
        return hash(config)

    def _trigger_solver_warmup(self):
        """Trigger background solver warmup if needed.

        Note: Warmup is only effective for augmented_lagrangian solver.
        jaxls requires recompilation when problem structure changes.
        """
        if not self._enable_motion_planning:
            return
        if len(self._waypoints) < 2:
            return
        if self._warmup_in_progress:
            return

        # Only warmup for augmented_lagrangian (jaxls doesn't benefit)
        if not hasattr(self, '_mp_solver_dropdown'):
            return
        solver_type = self._mp_solver_dropdown.value
        if solver_type not in ('augmented_lagrangian', 'gradient_descent'):
            return

        # Check if config changed
        config_hash = self._get_warmup_config_hash()
        if config_hash == self._warmup_config_hash:
            return

        self._warmup_in_progress = True
        self._warmup_config_hash = config_hash

        self._warmup_thread = threading.Thread(
            target=self._warmup_solver_background, daemon=True
        )
        self._warmup_thread.start()

    def _warmup_solver_background(self):
        """Warmup solver JIT compilation in background thread."""
        try:
            import numpy as np

            from skrobot.planner.trajectory_optimization import TrajectoryProblem
            from skrobot.planner.trajectory_optimization.solvers import create_solver

            if not self._robot_models:
                return

            robot_id = next(iter(self._robot_models))
            robot_model = self._robot_models[robot_id]

            # Get planning group
            group_name = self._selected_planning_group
            if not group_name or robot_id not in self._ik_targets:
                return

            target = self._ik_targets[robot_id].get(group_name)
            if target is None:
                return

            link_list = target['link_list']
            move_target = target['end_coords']
            len(link_list)

            # Get GUI parameters
            n_segments = len(self._waypoints) - 1
            points_per_seg = int(self._mp_n_points.value)
            total_points = (points_per_seg - 1) * n_segments + 1
            solver_type = self._mp_solver_dropdown.value
            smoothness_w = float(self._mp_smoothness_weight.value)
            collision_w = float(self._mp_collision_weight.value)
            use_self_collision = self._mp_self_collision.value
            use_cartesian = self._mp_cartesian_interp.value
            use_task_space_wp = self._mp_task_space_wp.value
            max_iters = int(self._mp_max_iterations.value)

            # Create a minimal problem with same structure
            problem = TrajectoryProblem(
                robot_model=robot_model,
                link_list=link_list,
                n_waypoints=total_points,
                dt=0.1,
                move_target=move_target,
            )

            problem.add_smooth_trajectory_costs(
                weight=smoothness_w,
                use_high_precision=True,
            )

            # Add joint velocity limit to prevent large jumps between waypoints
            # Scale=0.3 limits to 30% of max velocity for smoother trajectories
            problem.add_joint_velocity_limit(scale=0.3)

            # Add collision cost if obstacles exist
            if self._obstacle_link_ids and collision_w > 0:
                # Use dummy obstacles for warmup
                dummy_obstacles = [{
                    'type': 'sphere',
                    'center': [0.0, 0.0, -10.0],
                    'radius': 0.01,
                }]
                problem.add_collision_cost(
                    collision_link_list=link_list,
                    world_obstacles=dummy_obstacles,
                    weight=collision_w,
                    activation_distance=0.05,
                )
                if use_self_collision:
                    # Use soft cost for self-collision for smoother trajectories
                    problem.add_self_collision_cost(
                        weight=collision_w,
                        activation_distance=0.02,
                        as_constraint=False,  # Soft cost for smoother trajectories
                    )

            # Add cartesian path cost structure if enabled
            if use_cartesian and move_target is not None:
                ee_pos = move_target.worldpos()
                ee_rot = move_target.worldrot()
                dummy_positions = np.tile(ee_pos, (total_points, 1))
                dummy_rotations = np.tile(ee_rot, (total_points, 1, 1))
                problem.add_cartesian_path_cost(
                    target_positions=dummy_positions,
                    target_rotations=dummy_rotations,
                    weight=1000.0,
                    rotation_weight=1.0,
                )

            # Add EE waypoint costs if task-space waypoints enabled
            if use_task_space_wp and move_target is not None:
                problem.set_fixed_endpoints(start=True, end=False)
                ee_pos = move_target.worldpos()
                ee_rot = move_target.worldrot()
                problem.add_ee_waypoint_cost(
                    total_points - 1,
                    ee_pos, ee_rot,
                    position_weight=100.0,
                    rotation_weight=10.0,
                )

            # Create solver and do warmup solve
            solver = create_solver(
                solver_type, max_iterations=max_iters, verbose=False
            )

            # Create dummy initial trajectory
            start_angles = np.array([
                link.joint.joint_angle() for link in link_list
            ])
            initial_traj = np.tile(start_angles, (total_points, 1))

            # Do warmup solve (triggers JIT compilation)
            solver.solve(problem, initial_traj)

            # Cache the warmed-up solver
            with self._mp_lock:
                self._cached_mp_solver = solver
                self._cached_mp_solver_type = solver_type

        except Exception as e:
            print(f"[Warmup] Warning: {e}")
        finally:
            self._warmup_in_progress = False

    def _start_planning(self):
        """Start trajectory planning in a background thread."""
        if self._is_planning:
            return
        if len(self._waypoints) < 2:
            self._mp_status_text.content = (
                "**Need at least 2 waypoints to plan**"
            )
            return

        self._is_planning = True
        self._update_mp_status()

        self._planning_thread = threading.Thread(
            target=self._plan_trajectory, daemon=True
        )
        self._planning_thread.start()

    def _plan_trajectory(self):
        """Execute trajectory planning between waypoints (runs in background thread)."""
        try:
            from skrobot.planner.trajectory_optimization import TrajectoryProblem
            from skrobot.planner.trajectory_optimization.solvers import create_solver
            from skrobot.planner.trajectory_optimization.trajectory import interpolate_trajectory

            if not self._robot_models:
                return

            robot_id = next(iter(self._robot_models))
            robot_model = self._robot_models[robot_id]

            # Determine link_list and move_target from selected planning group
            link_list = None
            move_target = None
            group_name = self._selected_planning_group

            if group_name and robot_id in self._ik_targets:
                target = self._ik_targets[robot_id].get(group_name)
                if target is not None:
                    link_list = target['link_list']
                    move_target = target['end_coords']

            if link_list is None:
                # Fallback: use the first available IK group
                if robot_id in self._ik_targets and self._ik_targets[robot_id]:
                    first_group = next(iter(self._ik_targets[robot_id]))
                    target = self._ik_targets[robot_id][first_group]
                    link_list = target['link_list']
                    move_target = target['end_coords']
                    group_name = first_group

            if link_list is None:
                self._mp_status_text.content = "**No planning group available**"
                self._is_planning = False
                return

            # Get planning parameters from GUI
            n_points = int(self._mp_n_points.value)
            smoothness_w = float(self._mp_smoothness_weight.value)
            collision_w = float(self._mp_collision_weight.value)
            max_iters = int(self._mp_max_iterations.value)
            solver_type = self._mp_solver_dropdown.value
            use_self_collision = self._mp_self_collision.value
            use_cartesian = self._mp_cartesian_interp.value
            use_posture_reg = self._mp_posture_reg.value
            posture_w = float(self._mp_posture_weight.value)
            use_task_space_wp = self._mp_task_space_wp.value
            ee_wp_pos_w = float(self._mp_ee_wp_pos_weight.value)
            ee_wp_rot_w = float(self._mp_ee_wp_rot_weight.value)

            # Extract group joint angles for each waypoint
            waypoint_angles = []
            for wp in self._waypoints:
                if group_name in wp['group_angles']:
                    waypoint_angles.append(wp['group_angles'][group_name])
                else:
                    # Extract from full angle_vector
                    with self._preserved_angle_vector(
                        robot_model, update_links=False
                    ):
                        robot_model.angle_vector(wp['angle_vector'])
                        angles = np.array(
                            [link.joint.joint_angle() for link in link_list]
                        )
                        waypoint_angles.append(angles)

            # When task-space waypoints are enabled, re-solve IK for
            # non-start waypoints using the nominal pose (start angles)
            # as seed so the optimizer begins from a posture-friendly
            # configuration.
            ee_wp_targets = {}  # wp_index -> {pos, rot}
            if use_task_space_wp and move_target is not None:
                from skrobot.coordinates import Coordinates

                nominal_angles = waypoint_angles[0]

                # Compute EE poses for all non-start waypoints
                target_coords_list = []
                wp_indices = list(range(1, len(waypoint_angles)))
                with self._preserved_angle_vector(
                    robot_model, update_links=False
                ):
                    for wp_i in wp_indices:
                        for link, angle in zip(
                            link_list, waypoint_angles[wp_i]
                        ):
                            link.joint.joint_angle(angle)
                        ee_pos = move_target.worldpos().copy()
                        ee_rot = move_target.worldrot().copy()
                        ee_wp_targets[wp_i] = {
                            'pos': ee_pos, 'rot': ee_rot,
                        }
                        target_coords_list.append(
                            Coordinates(pos=ee_pos, rot=ee_rot))

                # Build initial angles: full robot angle_vector with
                # group joints set to nominal pose
                joint_indices = [
                    robot_model.angle_vector_index(link.joint)
                    for link in link_list
                ]
                nominal_av = robot_model.angle_vector().copy()
                for idx, val in zip(joint_indices, nominal_angles):
                    nominal_av[idx] = val
                init_angles_batch = np.tile(
                    nominal_av, (len(target_coords_list), 1))

                try:
                    solutions, success_flags, _ = \
                        robot_model.batch_inverse_kinematics(
                            target_coords_list,
                            move_target=move_target,
                            link_list=link_list,
                            initial_angles=init_angles_batch,
                            stop=50,
                            thre=0.005,
                            rthre=np.deg2rad(5.0),
                            attempts_per_pose=10,
                        )
                    for i, (sol, ok) in enumerate(
                        zip(solutions, success_flags)
                    ):
                        wp_i = wp_indices[i]
                        if ok:
                            waypoint_angles[wp_i] = sol[joint_indices]
                except Exception as e:
                    print(f"[Motion Planning] Batch IK failed: {e}")

            # Detect world obstacles
            world_obstacles = self._detect_world_obstacles()

            # Determine collision link list (use the planning group's links)
            coll_link_list = list(link_list)

            # Build a single trajectory spanning all waypoints.
            # Intermediate waypoints are pinned via equality constraints
            # so that only one analyze()+solve() call is needed.
            n_segments = len(waypoint_angles) - 1
            points_per_seg = n_points
            total_points = (points_per_seg - 1) * n_segments + 1

            # Build initial trajectory
            cartesian_target_positions = None
            cartesian_target_rotations = None
            if use_cartesian and move_target is not None:
                initial_traj, cartesian_target_positions, \
                    cartesian_target_rotations = \
                    self._build_cartesian_initial_trajectory(
                        robot_model, link_list, move_target,
                        waypoint_angles, n_segments, points_per_seg,
                    )
            else:
                # Joint-space linear interpolation
                segments = []
                for seg_idx in range(n_segments):
                    seg = interpolate_trajectory(
                        waypoint_angles[seg_idx],
                        waypoint_angles[seg_idx + 1],
                        points_per_seg,
                    )
                    if seg_idx > 0:
                        seg = seg[1:]
                    segments.append(seg)
                initial_traj = np.concatenate(segments, axis=0)

            problem = TrajectoryProblem(
                robot_model=robot_model,
                link_list=link_list,
                n_waypoints=total_points,
                dt=0.1,
                move_target=move_target,
            )

            # When task-space waypoints are enabled, the end waypoint
            # is constrained by EE pose only (not joint angles).
            if use_task_space_wp and move_target is not None:
                problem.set_fixed_endpoints(start=True, end=False)
                n_wps = len(waypoint_angles)
                end_target = ee_wp_targets[n_wps - 1]
                problem.add_ee_waypoint_cost(
                    total_points - 1,
                    end_target['pos'], end_target['rot'],
                    position_weight=ee_wp_pos_w,
                    rotation_weight=ee_wp_rot_w,
                )

            problem.add_smooth_trajectory_costs(
                weight=smoothness_w,
                use_high_precision=True,
            )

            # Add joint velocity limit to prevent large jumps between waypoints
            # Scale=0.3 limits to 30% of max velocity for smoother trajectories
            problem.add_joint_velocity_limit(scale=0.3)

            if use_posture_reg and posture_w > 0:
                nominal_angles = waypoint_angles[0]
                problem.add_posture_cost(nominal_angles, weight=posture_w)

            if cartesian_target_positions is not None:
                cartesian_w = float(self._mp_cartesian_weight.value)
                problem.add_cartesian_path_cost(
                    target_positions=cartesian_target_positions,
                    target_rotations=cartesian_target_rotations,
                    weight=cartesian_w,
                    rotation_weight=1.0,
                )

            activation_dist = float(self._mp_activation_dist.value)
            if world_obstacles and collision_w > 0:
                problem.add_collision_cost(
                    collision_link_list=coll_link_list,
                    world_obstacles=world_obstacles,
                    weight=collision_w,
                    activation_distance=activation_dist,
                )
                if use_self_collision:
                    # Use soft cost for self-collision for smoother trajectories
                    # This allows smoother trajectories by balancing
                    # smoothness vs self-collision avoidance
                    problem.add_self_collision_cost(
                        weight=collision_w,
                        activation_distance=0.02,
                        as_constraint=False,  # Soft cost, not hard constraint
                    )
            elif use_self_collision and collision_w > 0:
                dummy_obstacles = [{
                    'type': 'sphere',
                    'center': [0.0, 0.0, -1000.0],
                    'radius': 0.001,
                }]
                problem.add_collision_cost(
                    collision_link_list=coll_link_list,
                    world_obstacles=dummy_obstacles,
                    weight=0.0,
                    activation_distance=0.0,
                    as_constraint=False,  # Just for FK setup
                )
                # Use soft cost for self-collision for smoother trajectories
                problem.add_self_collision_cost(
                    weight=collision_w,
                    activation_distance=0.02,
                    as_constraint=False,  # Soft cost, not hard constraint
                )

            # Pin intermediate waypoints
            for wp_i in range(1, n_segments):
                traj_idx = (points_per_seg - 1) * wp_i
                if use_task_space_wp and wp_i in ee_wp_targets:
                    # Task-space: constrain only EE pose, not joint angles
                    target = ee_wp_targets[wp_i]
                    problem.add_ee_waypoint_cost(
                        traj_idx, target['pos'], target['rot'],
                        position_weight=ee_wp_pos_w,
                        rotation_weight=ee_wp_rot_w,
                    )
                else:
                    # Joint-space: fix all joint angles (default)
                    problem.add_waypoint_constraint(
                        traj_idx, waypoint_angles[wp_i]
                    )

            if (self._cached_mp_solver is None
                    or self._cached_mp_solver_type != solver_type):
                # First time using this solver - may need compilation
                if solver_type == 'jaxls':
                    self._mp_status_text.content = "**Compiling optimizer...**"
                solver = create_solver(
                    solver_type, max_iterations=max_iters, verbose=False
                )
                self._cached_mp_solver = solver
                self._cached_mp_solver_type = solver_type
            else:
                solver = self._cached_mp_solver
                solver.max_iterations = max_iters

            self._mp_status_text.content = "**Optimizing trajectory...**"
            result = solver.solve(problem, initial_traj)
            self._planned_trajectory = result.trajectory

            # Store planning metadata
            self._planning_link_list = link_list
            self._planning_group_name = group_name
            self._planning_robot_id = robot_id

            # Render trajectory ghosts
            self._clear_trajectory_ghosts()
            if hasattr(self, '_mp_show_trajectory') and self._mp_show_trajectory.value:
                self._render_trajectory_ghosts()

            self._mp_status_text.content = (
                f"**Planning complete!** {len(self._planned_trajectory)} steps"
            )

        except Exception as e:
            self._mp_status_text.content = f"**Planning failed:** {e}"
            print(f"[Motion Planning] Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._is_planning = False

    def _render_trajectory_ghosts(self):
        """Render ghost robots along the planned trajectory."""
        if self._planned_trajectory is None:
            return
        if not self._robot_models:
            return

        robot_id = self._planning_robot_id
        robot_model = self._robot_models.get(robot_id)
        if robot_model is None:
            return

        link_list = self._planning_link_list
        n_steps = len(self._planned_trajectory)

        # Show a subset of ghosts (every N-th step) to avoid clutter
        max_ghosts = 8
        step_interval = max(1, n_steps // max_ghosts)
        ghost_indices = list(range(0, n_steps, step_interval))
        # Always include last step
        if ghost_indices[-1] != n_steps - 1:
            ghost_indices.append(n_steps - 1)

        with self._preserved_angle_vector(robot_model):
            for ghost_idx, traj_idx in enumerate(ghost_indices):
                step_angles = self._planned_trajectory[traj_idx]
                # Apply group angles to robot
                for i, link in enumerate(link_list):
                    link.joint.joint_angle(float(step_angles[i]))
                av = robot_model.angle_vector().copy()

                # Compute opacity: fade from transparent to less transparent
                t = traj_idx / max(n_steps - 1, 1)
                opacity = 0.1 + 0.2 * t

                handles = self._render_ghost_robot(
                    robot_model, av,
                    ghost_id=f"traj_{ghost_idx}",
                    opacity=opacity,
                    color=(255, 165, 0),  # Orange for trajectory
                )
                self._trajectory_ghost_handles.append(handles)

    def _toggle_trajectory_visibility(self):
        """Toggle visibility of trajectory ghost robots."""
        if not hasattr(self, '_mp_show_trajectory'):
            return
        visible = self._mp_show_trajectory.value
        if visible and not self._trajectory_ghost_handles and self._planned_trajectory is not None:
            self._render_trajectory_ghosts()
        elif not visible:
            self._clear_trajectory_ghosts()

    def _toggle_animation(self):
        """Toggle animation playback."""
        if self._is_animating:
            self._stop_animation()
        else:
            self._start_animation()

    def _start_animation(self):
        """Start animation playback in a background thread."""
        if self._planned_trajectory is None:
            self._mp_status_text.content = "**No trajectory to animate**"
            return
        if self._is_animating:
            return

        self._is_animating = True
        self._mp_play_btn.name = "Stop"
        self._mp_progress.value = 0.0
        self._update_mp_status()

        self._animation_thread = threading.Thread(
            target=self._animate_trajectory, daemon=True
        )
        self._animation_thread.start()

    def _stop_animation(self):
        """Stop animation playback."""
        self._is_animating = False
        self._mp_play_btn.name = "Play"
        self._update_mp_status()

    def _animate_trajectory(self):
        """Animate the planned trajectory step by step (runs in background thread)."""
        try:
            if self._planned_trajectory is None:
                return

            robot_id = self._planning_robot_id
            robot_model = self._robot_models.get(robot_id)
            if robot_model is None:
                return

            link_list = self._planning_link_list
            n_steps = len(self._planned_trajectory)

            # Start from current progress position
            start_progress = self._mp_progress.value
            start_idx = int(start_progress * (n_steps - 1))

            for step_idx in range(start_idx, n_steps):
                if not self._is_animating:
                    break

                step_angles = self._planned_trajectory[step_idx]

                # Apply joint angles
                for i, link in enumerate(link_list):
                    link.joint.joint_angle(float(step_angles[i]))

                self.redraw()
                self._sync_joint_sliders(robot_id)

                # Update progress slider
                progress = step_idx / max(n_steps - 1, 1)
                with self._ik_update_guard():
                    self._mp_progress.value = progress

                # Compute sleep based on speed
                speed = self._mp_speed.value
                time.sleep(0.05 / speed)

        except Exception as e:
            print(f"[Animation] Error: {e}")
        finally:
            self._is_animating = False
            self._mp_play_btn.name = "Play"
            self._update_mp_status()

    def _scrub_trajectory(self):
        """Jump to a specific position in the trajectory based on progress slider."""
        if self._updating_from_ik:
            return
        if self._planned_trajectory is None:
            return
        if self._is_animating:
            return

        robot_id = self._planning_robot_id
        robot_model = self._robot_models.get(robot_id)
        if robot_model is None:
            return

        link_list = self._planning_link_list
        n_steps = len(self._planned_trajectory)
        progress = self._mp_progress.value

        step_idx = int(progress * (n_steps - 1))
        step_idx = np.clip(step_idx, 0, n_steps - 1)

        step_angles = self._planned_trajectory[step_idx]
        for i, link in enumerate(link_list):
            link.joint.joint_angle(float(step_angles[i]))

        self.redraw()
        self._sync_joint_sliders(robot_id)

    def _setup_motion_planning_callbacks(self, robot_model):
        """Set up motion planning integration after a robot is added.

        Parameters
        ----------
        robot_model : RobotModel
            The robot model that was just added.
        """
        robot_id = id(robot_model)

        # Populate planning group dropdown from IK groups
        if robot_id in self._ik_targets and self._ik_targets[robot_id]:
            group_names = list(self._ik_targets[robot_id].keys())
            options = ["(none)"] + group_names
            self._mp_group_dropdown.options = options
            if len(group_names) == 1:
                self._mp_group_dropdown.value = group_names[0]
                self._selected_planning_group = group_names[0]
            elif len(group_names) > 1:
                # Default to first arm-like group if available
                arm_groups = [g for g in group_names if 'arm' in g.lower()]
                if arm_groups:
                    self._mp_group_dropdown.value = arm_groups[0]
                    self._selected_planning_group = arm_groups[0]
                else:
                    self._mp_group_dropdown.value = group_names[0]
                    self._selected_planning_group = group_names[0]

    def draw_grid(self, width: float = 20.0, height: float = -0.001):
        self._server.scene.add_grid(
            "/grid",
            width=20.0,
            height=20.0,
            position=np.array([0.0, 0.0, -0.01]),
        )

    def _add_line_string(self, name: str, link: LineString):
        """Add a ``LineString`` to the scene as viser line segments.

        The polyline is stored as a :class:`trimesh.path.Path3D`, whose
        vertices live in the link frame; the segments are handed to viser
        as-is and the link's world pose is applied to the scene node so
        that :meth:`redraw` can keep it in sync.

        Parameters
        ----------
        name : str
            Scene node name.
        link : skrobot.model.primitives.LineString
            The polyline to render.

        Returns
        -------
        viser.LineSegmentsHandle or None
            The created handle, or ``None`` when the polyline holds no
            drawable segment.
        """
        mesh = link.visual_mesh
        segments, entity_indices = polyline_segments(mesh)
        if len(segments) == 0:
            warnings.warn(
                "LineString '{}' has no drawable segment; skipping.".format(
                    link.name),
                UserWarning)
            return None

        colors = polyline_segment_colors(mesh, entity_indices)
        if colors is None:
            colors = np.array(_DEFAULT_LINE_COLOR, dtype=np.uint8)
        else:
            # viser wants a color per segment endpoint.
            colors = np.repeat(colors[:, None, :], 2, axis=1)

        kwargs = {}
        if _LINE_SEGMENTS_SUPPORTS_THICKNESS:
            kwargs['thickness'] = self._line_thickness
        else:
            warnings.warn(
                'viser {} draws line segments with a screen-space width; '
                'line_thickness={} is ignored. Upgrade to viser >= 1.1 for '
                'world-space line thickness.'.format(
                    viser.__version__, self._line_thickness),
                UserWarning)
        return self._server.scene.add_line_segments(
            name,
            points=segments,
            colors=colors,
            wxyz=matrix2quaternion(link.worldrot()),
            position=link.worldpos(),
            **kwargs)

    def _add_link(self, link: Link, is_obstacle: bool = False):
        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder

        assert isinstance(link, Link)
        link_id = str(id(link))
        if link_id in self._linkid_to_handle:
            return

        # Track obstacles for collision visualization
        if is_obstacle and isinstance(link, (Sphere, Box, Cylinder)):
            self._obstacle_link_ids.add(link_id)

        handle = None
        if isinstance(link, Sphere):
            # Although sphere can be treated as trimesh, naively rendering
            # it requires high cost. Therefore, we use an analytic sphere.
            color = link.visual_mesh.visual.face_colors[0, :3]
            alpha = link.visual_mesh.visual.face_colors[0, 3]
            if alpha > 1.0:
                alpha = alpha / 255.0
            # Store original color for collision visualization
            if is_obstacle:
                self._obstacle_original_colors[link_id] = tuple(color)
            handle = self._server.scene.add_icosphere(
                link_id,
                radius=link.radius,
                position=link.worldpos(),
                color=color,
                opacity=alpha)
        elif isinstance(link, Axis):
            handle = self._server.scene.add_frame(
                    link_id,
                    axes_length=link.axis_length,
                    axes_radius=link.axis_radius,
                    wxyz=matrix2quaternion(link.worldrot()),
                    position=link.worldpos(),
                )
        elif isinstance(link, PointCloudLink):
            mesh = link.visual_mesh
            assert isinstance(mesh, trimesh.PointCloud)
            if len(mesh.colors) > 0:
                colors = mesh.colors[:, :3]
            else:
                colors = np.zeros(3)
            self._server.scene.add_point_cloud(
                    link_id,
                    points=mesh.vertices,
                    colors=colors,
                    point_size=0.002,  # TODO(HiroIshida): configurable
                )
        elif isinstance(link, LineString):
            handle = self._add_line_string(link_id, link)
        elif _has_texture_image(link.visual_mesh) \
                and not getattr(link, 'color_overridden', False):
            handle = self._add_textured_link(link_id, link)
        else:
            mesh = link.concatenated_visual_mesh
            if mesh is not None:
                # Store original color for Box/Cylinder obstacles
                if is_obstacle and isinstance(link, (Box, Cylinder)):
                    # Extract color from mesh if available
                    if hasattr(mesh.visual, 'face_colors'):
                        fc = mesh.visual.face_colors
                        if len(fc) > 0:
                            self._obstacle_original_colors[link_id] = tuple(
                                fc[0, :3])
                        else:
                            self._obstacle_original_colors[link_id] = (
                                100, 100, 100)
                    else:
                        self._obstacle_original_colors[link_id] = (
                            100, 100, 100)
                handle = self._server.scene.add_mesh_trimesh(
                        link_id,
                        mesh=_alpha_blended_mesh(mesh),
                        wxyz=matrix2quaternion(link.worldrot()),
                        position=link.worldpos(),
                    )

        if handle is not None:
            self._linkid_to_link[link_id] = link
            self._linkid_to_handle[link_id] = handle

    def _add_textured_link(self, link_id, link):
        """Add a link whose visual meshes carry texture images.

        ``concatenated_visual_mesh`` packs the meshes' images into one
        atlas, which cannot repeat a tiled texture (UVs outside 0 .. 1
        get squeezed into the atlas cell) and can outgrow the browser's
        texture size limit. Instead, each mesh is sent on its own under
        a frame at the link's pose: the frame is the handle that moves
        with the link, and removing it removes the meshes too.

        Parameters
        ----------
        link_id : str
            Scene node name of the link.
        link : skrobot.model.Link
            Link to add.

        Returns
        -------
        viser.FrameHandle
            Frame carrying the link's meshes.
        """
        meshes = link.visual_mesh
        if not isinstance(meshes, (list, tuple)):
            meshes = [meshes]
        handle = self._server.scene.add_frame(
            link_id,
            show_axes=False,
            wxyz=matrix2quaternion(link.worldrot()),
            position=link.worldpos(),
        )
        for i, mesh in enumerate(meshes):
            self._server.scene.add_mesh_trimesh(
                '{}/visual_{}'.format(link_id, i),
                mesh=_alpha_blended_mesh(mesh),
            )
        return handle

    def _ensure_gui_initialized(self):
        """Initialize GUI section folders in the correct order."""
        if hasattr(self, '_gui_initialized'):
            return
        self._gui_initialized = True

        # Create section folders in desired order
        self._joint_angles_folder = self._server.gui.add_folder(
            "Joint Angles", expand_by_default=True
        )
        if self._enable_ik:
            self._ik_controls_folder = self._server.gui.add_folder(
                "IK Controls", expand_by_default=True
            )
            with self._ik_controls_folder:
                self._ik_constrain_rotation = self._server.gui.add_checkbox(
                    "Constrain Rotation", initial_value=True
                )
                self._batch_ik_samples = self._server.gui.add_slider(
                    "Batch IK Attempts",
                    min=1,
                    max=2000,
                    step=10,
                    initial_value=50,
                )
                self._server.gui.add_markdown(
                    "*JAX batch IK: faster interactive solving*"
                )
        self._export_folder = self._server.gui.add_folder(
            "Export Joint Angles", expand_by_default=False
        )

        # Obstacles management folder
        self._setup_obstacles_gui()

        if self._enable_motion_planning:
            self._setup_motion_planning_gui()

    def add(self, geometry: Union[Link, CascadedLink], **kwargs):
        from skrobot.model.primitives import Box
        from skrobot.model.primitives import Cylinder

        if isinstance(geometry, Link):
            # Single link added directly is treated as obstacle if primitive
            is_obstacle = isinstance(geometry, (Sphere, Box, Cylinder))
            self._add_link(geometry, is_obstacle=is_obstacle)
        elif isinstance(geometry, CascadedLink):
            for link in geometry.link_list:
                self._add_link(link, is_obstacle=False)
            if isinstance(geometry, RobotModel):
                # Always register robot model for collision checking
                robot_id = id(geometry)
                self._robot_models[robot_id] = geometry
                # Clear collision spheres cache when robot is added
                self._collision_spheres_cache = None
                self._ensure_gui_initialized()
                self._add_joint_sliders(geometry)
                if self._enable_ik:
                    self._setup_ik_controls(geometry)
                if self._enable_motion_planning:
                    self._setup_motion_planning_callbacks(geometry)
        else:
            raise TypeError("geometry must be Link or CascadedLink")

    def show(self, open_browser=True):
        """Print the viewer URL and optionally open it in a web browser.

        Parameters
        ----------
        open_browser : bool, optional
            If True (default), call :func:`webbrowser.open` to launch the
            URL in the user's default browser. Set this to False on
            headless / remote / CI environments where
            :func:`webbrowser.open` would fall back to a text-mode
            browser (``w3m``, ``lynx``, ``elinks``...) that takes over
            the terminal, or where the desktop session is not on the
            machine running this code (SSH, devcontainer, Codespaces,
            WSL2 without browser bridge, etc.). The URL is always
            printed to stdout so the user can open it themselves.

        Notes
        -----
        The Viser HTTP/WebSocket server is started inside
        :meth:`__init__`; this method only handles the convenience of
        opening a browser. Callers can therefore safely skip ``show()``
        and copy the URL from their own logs if they prefer.
        """
        host = self._server.get_host()
        port = self._server.get_port()
        # 0.0.0.0 is not a valid browser URL
        if host == "0.0.0.0":
            host = "localhost"
        url = f"http://{host}:{port}"
        print("viser viewer running at: {}".format(url), flush=True)
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception as e:
                # webbrowser.open() can hit OSError when no browser is
                # registered (some headless containers); fall through
                # quietly — the URL is already printed.
                warnings.warn(
                    "Failed to open browser for viser viewer "
                    "({}). The URL is printed above; "
                    "open it manually, or pass "
                    "show(open_browser=False) to silence this.".format(e),
                    RuntimeWarning,
                    stacklevel=2,
                )

    def redraw(self):
        for link_id, handle in self._linkid_to_handle.items():
            link = self._linkid_to_link[link_id]
            self._update_handle_pose(
                handle, link.worldpos(), link.worldrot())

        # Sync all IK targets if IK is enabled
        if self._enable_ik:
            for robot_id in self._ik_targets:
                self._sync_ik_targets(robot_id)

        # Check and visualize collisions if enabled
        if self._collision_check_enabled and self._obstacle_link_ids:
            collision_states = self._check_obstacle_collisions()
            self._update_obstacle_colors(collision_states)

    def delete(self, geometry: Union[Link, CascadedLink]):
        if isinstance(geometry, Link):
            links = [geometry]
        elif isinstance(geometry, CascadedLink):
            links = geometry.link_list
        else:
            raise TypeError("geometry must be Link or CascadedLink")

        for link in links:
            link_id = str(id(link))
            if link_id not in self._linkid_to_handle:
                continue
            handle = self._linkid_to_handle[link_id]
            handle.remove()
            self._linkid_to_link.pop(link_id)
            self._linkid_to_handle.pop(link_id)
            # Clean up obstacle tracking data
            self._obstacle_link_ids.discard(link_id)
            self._obstacle_original_colors.pop(link_id, None)
            self._obstacle_collision_state.pop(link_id, None)

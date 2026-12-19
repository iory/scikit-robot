"""Convert a URDF into a USD physics articulation for Isaac Sim / PhysX.

Walks the raw parsed URDF and emits a USD stage with a UsdPhysics
articulation -- one rigid body per link (mass + regularized inertia), visual meshes embedded with
per-vertex ``displayColor`` (USD renders vertex colours natively, unlike STL/
MJCF) and, when the mesh file carries a PBR material (glTF ``metallicFactor`` /
``roughnessFactor``, as sw2robot writes them from the SolidWorks appearance), a
``UsdPreviewSurface`` material bound to the mesh so Isaac Sim's RTX renderer
shows aluminium as aluminium. A glTF base-colour texture comes along too: the
mesh gets its UVs as ``primvars:st`` and the material a ``UsdUVTexture`` reading
the image, written next to the USD under ``textures/``. Then convex collision
meshes, and
revolute/prismatic/fixed joints (limits + position drives). A fixed joint welds
the base to the world.

Every mesh prim (visual and collision) records the URDF ``<mesh filename>`` it
came from in its customData under ``skrobot:sourceMesh``.

USD authoring only needs ``usd-core`` (pip), so this runs anywhere -- author the
USD on a laptop, load it in Isaac Sim on a GPU box. Entry point: :func:`urdf_to_usd`.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from skrobot.urdf.sanitize import sanitize_name
from skrobot.urdf.sanitize import unique_sanitized_names
from skrobot.utils.convex_decomposition import convex_decomposition
from skrobot.utils.convex_decomposition import is_coacd_available


# Floors for massless URDF frame links (see urdf_to_usd). A rigid body with no
# collider and no authored mass makes PhysX assign a negative mass -> NaN
# articulation dynamics; these tiny positive values keep such frames valid.
_MASSLESS_FLOOR_KG = 1e-5
_MASSLESS_INERTIA_FLOOR = 1e-6

# Prims urdf_to_usd adds itself: the planar mobile base's dummy links under
# /robot and the base joints under /robot/joints.
_PLANAR_BASE_LINKS = ("base_anchor", "base_planar_x", "base_planar_y")
# Floor of the armature [kg m^2] of a revolute joint that others follow: a pinion's
# own inertia is so small next to the fingers it moves that the coupling and the
# contacts become ill-conditioned.
_MIMIC_REFERENCE_ARMATURE = 1e-3
# Grip force per finger [N] above which a converted gripper is worth a warning:
# at 60 steps per second, fingers of some tens of grams start to sink into a light
# object at around 70 N.
_GRIP_FORCE_WARNING = 50.0
_BASE_JOINTS = ("base_anchor_fixed", "base_fixed", "base_x_joint",
                "base_y_joint", "base_yaw_joint")

# decompose_links=True auto-decomposes a link only when its single convex hull
# is at least this many times the true mesh volume, i.e. the link is measurably
# concave. Near-convex links (ratio ~1) keep the cheap single hull.
_DECOMPOSE_RATIO = 2.0

_NO_MESH_INERTIA_REASON = 'no collision or visual mesh geometry was found'


def _mat_to_gf(pxr, matrix):
    """4x4 column-vector numpy matrix -> USD Gf.Matrix4d (row-major, row-vector)."""
    from pxr import Gf
    m = np.asarray(matrix, dtype=float).T  # USD uses row vectors: transpose
    return Gf.Matrix4d(*[float(v) for v in m.flatten()])


def _quat_wxyz(pxr, rot3x3):
    from pxr import Gf

    from skrobot.coordinates.math import matrix2quaternion
    w, x, y, z = matrix2quaternion(np.asarray(rot3x3, dtype=float))
    return Gf.Quatf(float(w), float(x), float(y), float(z))


def _align_z_to(axis):
    """3x3 rotation mapping +Z onto the unit ``axis`` (so a USD joint whose token
    axis is Z rotates about the URDF axis)."""
    from skrobot.coordinates.math import rotation_matrix_z_to_axis
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-9:
        return np.eye(3)
    return rotation_matrix_z_to_axis(a)


def _joint_child_pose(joint, cfg=None):
    axis = np.asarray(getattr(joint, "axis", [0, 0, 1]), dtype=float)
    if joint.joint_type in ("revolute", "continuous") and np.linalg.norm(axis) < 1e-9:
        return np.asarray(joint.origin, dtype=float)
    return np.asarray(joint.get_child_pose(cfg), dtype=float)


def _fk_at(urdf, cfg):
    """World transform of every link with joint configuration ``cfg`` applied
    (name -> angle[rad]/displacement[m]); joints missing from ``cfg`` sit at
    zero. Used for the link poses the stage is written in and for the gravity
    torques the drive gains are sized by, both at the home pose."""
    cfg = dict(cfg or {})
    children = {}
    for j in urdf.joints:
        children.setdefault(j.parent, []).append(j)
    world = {urdf.base_link.name: np.eye(4)}

    def recurse(link_name):
        for j in children.get(link_name, []):
            q = cfg.get(j.name, None)
            world[j.child] = (
                world[link_name] @ _joint_child_pose(j, q)
            )
            recurse(j.child)
    recurse(urdf.base_link.name)
    return world


def _mimic_couplings(urdf):
    """Mimic joints that can be coupled (name -> (reference, multiplier, offset)),
    in URDF units (rad, m).

    A reference that is itself a mimic joint is followed to the joint that is
    actually driven. A mimic joint whose reference is missing, cannot move or
    leads back to itself is left out, with a warning: it stays an independent,
    driven joint."""
    movable = ("revolute", "continuous", "prismatic")
    joints = {j.name: j for j in urdf.joints}
    couplings = {}
    for joint in urdf.joints:
        if joint.mimic is None or joint.joint_type not in movable:
            continue
        multiplier, offset = 1.0, 0.0
        reference = joint
        seen = set()
        problem = None
        while reference.mimic is not None:
            seen.add(reference.name)
            mimic = reference.mimic
            offset += multiplier * float(mimic.offset)
            multiplier *= float(mimic.multiplier)
            if mimic.joint in seen:
                problem = 'follows itself through "{}"'.format(mimic.joint)
            elif mimic.joint not in joints:
                problem = 'follows "{}", which is not in the URDF'.format(mimic.joint)
            elif joints[mimic.joint].joint_type not in movable:
                problem = 'follows "{}", a {} joint'.format(
                    mimic.joint, joints[mimic.joint].joint_type)
            if problem is not None:
                break
            reference = joints[mimic.joint]
        if problem is not None:
            warnings.warn(
                'mimic joint "{}" {}; exported as an independent joint held by '
                'its own drive.'.format(joint.name, problem),
                RuntimeWarning, stacklevel=3)
            continue
        couplings[joint.name] = (reference.name, multiplier, offset)
    return couplings


def _positive_limit(joint, attribute):
    """``effort`` or ``velocity`` of the joint's URDF <limit>, or None when it is
    absent or 0 (many URDFs write 0 for "not specified")."""
    value = getattr(getattr(joint, "limit", None), attribute, None)
    return float(value) if value is not None and value > 0.0 else None


def _strong_grips(urdf, couplings):
    """Linear fingers driven through mimic joints with more than
    ``_GRIP_FORCE_WARNING`` (reference joint name -> force per finger [N]).

    The effort of the driven joint is shared equally by every finger it moves,
    itself included when it is a linear joint."""
    joints = {j.name: j for j in urdf.joints}
    travel = {}
    for name, (reference, multiplier, _) in couplings.items():
        if joints[name].joint_type == "prismatic":
            own = 1.0 if joints[reference].joint_type == "prismatic" else 0.0
            travel[reference] = travel.get(reference, own) + abs(multiplier)
    forces = {}
    for reference, ratio in travel.items():
        effort = _positive_limit(joints[reference], "effort")
        if effort is not None and effort > _GRIP_FORCE_WARNING * ratio > 0.0:
            forces[reference] = effort / ratio
    return forces


def _worstcase_gravity_torque(urdf, cfg, gravity):
    """Per-joint worst-case gravity torque (name -> |tau|), evaluated with the
    distal subtree at pose ``cfg``.

    For a revolute joint the gravity moment arm of a distal mass is its
    *perpendicular distance to the joint axis* -- which the joint's own rotation
    cannot exceed -- so ``sum(m_i * r_perp_i) * |g|`` is the max torque the drive
    must hold at ANY angle of that joint (config-independent for its own DOF).
    For a prismatic joint it is the gravity force projected on the slide axis.
    This is what the per-joint drive stiffness is sized against."""
    world = _fk_at(urdf, cfg)
    g = np.asarray(gravity, dtype=float)
    gmag = float(np.linalg.norm(g))
    children = {}
    for j in urdf.joints:
        children.setdefault(j.parent, []).append(j.child)

    def subtree(link):
        out = [link]
        for c in children.get(link, []):
            out += subtree(c)
        return out

    mass_com = {}
    for link in urdf.links:
        inr = getattr(link, "inertial", None)
        if inr is not None and getattr(inr, "mass", 0.0) and link.name in world:
            com_local = np.asarray(inr.origin, dtype=float)[:3, 3]
            com_world = (world[link.name] @ np.append(com_local, 1.0))[:3]
            mass_com[link.name] = (float(inr.mass), com_world)

    tau = {}
    for j in urdf.joints:
        if j.joint_type not in ("revolute", "continuous", "prismatic"):
            continue
        if j.parent not in world:
            continue
        tj = world[j.parent] @ np.asarray(j.origin, dtype=float)
        p = tj[:3, 3]
        a = tj[:3, :3] @ (np.asarray(getattr(j, "axis", [0, 0, 1]), dtype=float))
        a = a / (np.linalg.norm(a) or 1.0)
        distal = subtree(j.child)
        if j.joint_type == "prismatic":
            m_tot = sum(mass_com.get(l, (0.0, None))[0] for l in distal)
            tau[j.name] = abs(m_tot * float(a @ g))
        else:
            moment = 0.0
            for link in distal:
                if link in mass_com:
                    m, c = mass_com[link]
                    d = c - p
                    r_perp = float(np.linalg.norm(d - (d @ a) * a))
                    moment += m * r_perp
            tau[j.name] = gmag * moment
    return tau


def _regularized_inertia(inertial):
    """Return (mass, com3, diag3, principal_axes_3x3) from a URDF inertial,
    forced positive-definite + triangle-inequality (PhysX rejects bad inertia)."""
    # Keep this regularization logic in sync with
    # skrobot.utils.mjcf_converter._inertial_attrib.
    origin = np.asarray(getattr(inertial, "origin", np.eye(4)), dtype=float)
    com = origin[:3, 3]
    rot = origin[:3, :3]
    inertia = rot @ np.asarray(inertial.inertia, dtype=float) @ rot.T
    inertia = 0.5 * (inertia + inertia.T)
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] = -axes[:, 0]
    moments = np.clip(moments, 1e-9, None)
    lo, mid, hi = moments
    if hi > lo + mid:
        hi = lo + mid
    return float(inertial.mass), com, np.array([lo, mid, hi]), axes


def _diag_inertia(inertia, mass, com):
    """Diagonalize a 3x3 inertia tensor into (mass, com, diag3, axes), forced
    positive-definite + triangle-inequality (PhysX rejects bad inertia)."""
    inertia = 0.5 * (np.asarray(inertia, dtype=float) + np.asarray(inertia, dtype=float).T)
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] = -axes[:, 0]
    moments = np.clip(moments, 1e-9, None)
    lo, mid, hi = moments
    if hi > lo + mid:
        hi = lo + mid
    return float(mass), np.asarray(com, dtype=float), np.array([lo, mid, hi]), axes


def _is_placeholder_inertia(inertial):
    """True if the URDF inertia is (near-)isotropic with zero products of
    inertia -- almost always a default placeholder (e.g. ixx=iyy=izz=1e-4 for
    every arm link) rather than a real, geometry-derived tensor."""
    try:
        mat = np.asarray(inertial.inertia, dtype=float)
    except Exception:  # noqa: BLE001
        return False
    diag = np.diag(mat)
    mag = max(float(np.max(np.abs(diag))), 1e-12)
    # products of inertia negligible relative to the diagonal, and the three
    # diagonal moments (near-)equal -> isotropic placeholder.
    off = float(np.max(np.abs(mat - np.diag(diag))))
    return off <= 1e-3 * mag and float(np.ptp(diag)) <= 1e-3 * mag


def _drop_outlier_parts(parts):
    """Drop mesh submeshes whose centroid is a far outlier from the cluster.

    Some URDF meshes ship stray/degenerate submeshes (inverted normals -> negative
    volume, or geometry placed metres away from the link frame).
    Concatenating those into a collision convex hull makes a huge
    degenerate collider, and computing an inertia tensor from them yields
    mass*distance^2 garbage. Either destabilises the PhysX articulation. Keep only
    submeshes within a sane link scale of the median centroid."""
    if len(parts) <= 1:
        return parts
    coms = np.array([np.asarray(p.center_mass, dtype=float) for p in parts])
    med = np.median(coms, axis=0)
    dist = np.linalg.norm(coms - med, axis=1)
    threshold = max(0.15, 3.0 * float(np.median(dist)))
    kept = [p for p, d in zip(parts, dist) if d <= threshold]
    return kept or parts


def _inertia_from_mesh(link, mass, return_reason=False):
    """Compute (mass, com, diag3, axes) from a link's collision (else visual)
    meshes at the given mass.

    Parameters
    ----------
    link : skrobot.utils.urdf.Link
        Link whose geometry is inspected.
    mass : float
        Link mass to assign as uniform density over the measured mesh volume.
    return_reason : bool, optional
        If True, return ``(result_or_None, reason_or_None)`` so callers can
        distinguish "no mesh to measure" from a measurement failure.

    A well-conditioned inertia tensor is essential: a reduced-coordinate PhysX
    articulation with placeholder inertias (all links isotropic ~1e-4) is
    ill-conditioned and the position drives cannot hold against gravity at any
    stiffness. Deriving the tensor from the actual mesh geometry (uniform
    density scaled to the URDF mass) makes it physical, like the shipped robots."""
    import trimesh
    saw_mesh_geometry = False
    saw_triangle_mesh = False
    last_error = None
    for source in ("collisions", "visuals"):
        parts = []
        for vc in (getattr(link, source, []) or []):
            geom = getattr(vc, "geometry", None)
            mesh_geom = getattr(geom, "mesh", None) if geom is not None else None
            if mesh_geom is None:
                continue
            saw_mesh_geometry = True
            origin = np.asarray(getattr(vc, "origin", np.eye(4)), dtype=float)
            scale = getattr(mesh_geom, "scale", None)
            for m in (getattr(mesh_geom, "meshes", None) or []):
                if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
                    continue
                saw_triangle_mesh = True
                mm = m.copy()
                if scale is not None:
                    mm.apply_scale(np.asarray(scale, dtype=float))
                if not mm.is_watertight:
                    try:
                        mm = mm.convex_hull
                    except Exception as e:  # noqa: BLE001
                        last_error = (
                            'building a convex hull raised {}: {}'
                            .format(type(e).__name__, e))
                        continue
                mm.apply_transform(origin)
                parts.append(mm)
        if not parts:
            continue
        parts = _drop_outlier_parts(parts)
        try:
            combined = trimesh.util.concatenate(parts)
            vol = float(combined.volume)
            if vol <= 1e-12:
                last_error = 'the measured mesh volume was zero'
                continue
            combined.density = float(mass) / vol
            inertia = np.asarray(combined.moment_inertia, dtype=float)
            com = np.asarray(combined.center_mass, dtype=float)
            if not np.all(np.isfinite(inertia)):
                last_error = 'the measured inertia tensor was not finite'
                continue
            result = _diag_inertia(inertia, mass, com)
            if return_reason:
                return result, None
            return result
        except Exception as e:  # noqa: BLE001
            last_error = 'mesh inertia computation raised {}: {}'.format(
                type(e).__name__, e)
            continue
    if not return_reason:
        return None
    if not saw_mesh_geometry:
        return None, _NO_MESH_INERTIA_REASON
    if not saw_triangle_mesh:
        return None, 'mesh geometry existed but had no usable triangle meshes'
    if last_error is None:
        last_error = (
            'mesh geometry existed but no valid watertight parts remained')
    return None, last_error


def _submesh_pbr(m):
    """``(metallic, roughness, name)`` of a sub-mesh's PBR material, or None
    when its visual carries no metallic/roughness (vertex colours, COLLADA
    diffuse, no material at all).  glTF is the one URDF mesh format that can
    say how shiny a part is; trimesh exposes it as ``visual.material`` with
    ``metallicFactor`` / ``roughnessFactor``."""
    mat = getattr(getattr(m, "visual", None), "material", None)
    if mat is None:
        return None
    metallic = getattr(mat, "metallicFactor", None)
    roughness = getattr(mat, "roughnessFactor", None)
    if metallic is None and roughness is None:
        return None
    try:
        metallic = 0.0 if metallic is None else float(metallic)
        roughness = 0.5 if roughness is None else float(roughness)
    except (TypeError, ValueError):
        return None
    name = getattr(mat, "name", None)
    return (min(max(metallic, 0.0), 1.0), min(max(roughness, 0.0), 1.0),
            str(name) if name else None)


def _submesh_texture(m):
    """``(uv, image)`` of a sub-mesh's base-colour texture, or None.

    ``uv`` is (N, 2), one pair per vertex, in USD's convention (origin at the
    image's bottom-left): trimesh already flips glTF's top-left ``v`` on load.
    ``image`` is the PIL image of ``baseColorTexture``.
    """
    visual = getattr(m, "visual", None)
    uv = getattr(visual, "uv", None)
    mat = getattr(visual, "material", None)
    image = getattr(mat, "baseColorTexture", None) if mat is not None else None
    if image is None and mat is not None:
        image = getattr(mat, "image", None)
    if uv is None or image is None:
        return None
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) != len(m.vertices):
        return None
    return uv, image


def _has_own_color(m):
    """Whether a sub-mesh carries a colour of its own: vertex or face colours,
    a material colour, or a texture.  A URDF ``<material>`` paints only meshes
    that do not, the test :meth:`RobotModel._meshes_from_urdf_visual` applies
    and the one RViz applies per sub-mesh (its ``BaseWhite`` check)."""
    import trimesh
    visual = m.visual
    if not isinstance(visual, trimesh.visual.ColorVisuals):
        if _submesh_texture(m) is not None:
            return True
        visual = visual.to_color()
    if visual.kind is None:
        return False
    # vertex_colors: a to_color() result has no mesh to give face colours
    return not (np.asarray(visual.vertex_colors)
                == trimesh.visual.DEFAULT_COLOR).all()


def _submesh_geometry(mesh_geometry):
    """Yield (points, face_counts, face_indices, per_vertex_rgb_or_None, pbr,
    texture, own_color) for each sub-mesh of a URDF Mesh geometry; ``pbr`` is
    :func:`_submesh_pbr`, ``texture`` :func:`_submesh_texture` and
    ``own_color`` :func:`_has_own_color` of that sub-mesh."""
    import trimesh
    subs = [m for m in (getattr(mesh_geometry, "meshes", None) or [])
            if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0]
    scale = getattr(mesh_geometry, "scale", None)
    for m in subs:
        pts = np.asarray(m.vertices, dtype=float)
        if scale is not None:
            pts = pts * np.asarray(scale, dtype=float)
        faces = np.asarray(m.faces, dtype=int)
        counts = [3] * len(faces)
        indices = faces.flatten().tolist()
        rgb = None
        try:
            vc = m.visual.vertex_colors  # (N,4) uint8
            if vc is not None and len(vc) == len(pts):
                rgb = (np.asarray(vc)[:, :3] / 255.0).tolist()
        except Exception:
            pass
        if rgb is None:
            try:
                mc = m.visual.main_color
                rgb = [[mc[0] / 255.0, mc[1] / 255.0, mc[2] / 255.0]]
            except Exception:
                rgb = None
        if rgb is None:
            # TextureVisuals has neither vertex_colors nor main_color (both
            # raise AttributeError), so read the colour off the material.
            mat = getattr(m.visual, "material", None)
            for attr in ("main_color", "baseColorFactor", "diffuse"):
                c = getattr(mat, attr, None) if mat is not None else None
                if c is None:
                    continue
                c = np.asarray(c, dtype=float).ravel()
                if len(c) < 3:
                    continue
                if c.max() > 1.0:          # uint8 0..255 vs float 0..1
                    c = c / 255.0
                rgb = [c[:3].tolist()]
                break
        yield (pts.tolist(), counts, indices, rgb, _submesh_pbr(m),
               _submesh_texture(m), _has_own_color(m))


def urdf_to_usd(urdf, out_path, floating_base=False, drive_stiffness=1000.0,
                drive_damping=200.0, gravity=(0.0, 0.0, -9.81),
                self_collision=False, home_positions=None, mobile_base=False,
                base_drive_stiffness=1e5, base_drive_damping=1e4,
                base_limit=None,
                auto_gain=True, gain_max_scale=25.0, gain_ref_percentile=35.0,
                recompute_inertia=True, armature=0.0, inertia_floor=0.0,
                decompose_links=None, coacd_params=None,
                effort_limits=True, velocity_limits=True, mimic=True,
                mimic_natural_frequency=0.0):
    """Convert a URDF to a USD physics articulation written to ``out_path``
    (.usd/.usda). Returns the USD stage.

    Parameters
    ----------
    self_collision : bool
        If False (default), disable PhysX intra-articulation self-collision.
        Convex-hull link colliders overlap heavily at the zero configuration
        (a body's hull swallows the shoulder links mounted into it), so with
        self-collision on PhysX explodes the articulation to NaN on the first
        step. Ground/external collision is unaffected. This matches Isaac's
        URDF importer default; precise self-collision is handled one layer up
        (axon_safety), not by the physics engine.
    home_positions : dict[str, float] or None
        Per-joint home position (radians for revolute, metres for prismatic).
        Defaults to 0 for any joint not listed. The links are written in this
        pose, each joint's initial state (``PhysicsJointStateAPI``) is set to
        it and its position drive holds it, so the stage opens -- and renders
        without simulating -- in the pose it rests in. Use a collision-free reference pose here: the zero configuration
        of many robots self-collides, and although self-collision is disabled in
        PhysX the links still visibly interpenetrate at zero. Driving to a
        reset pose gives a clean, collision-free resting posture.
    base_limit : float or None
        With ``mobile_base``, how far [m] the base may travel from the origin
        along x and along y. ``None`` (default) leaves it free.
    decompose_links : bool, list[str], or None
        Which links get their collision mesh convex-DECOMPOSED with CoACD
        instead of reduced to a single convex hull. ``None`` (default) decomposes
        nothing; ``True`` decomposes every link whose single hull is measurably
        concave (hull volume >= _DECOMPOSE_RATIO x the mesh); a list of names (or
        substrings) decomposes exactly those links. Requires the ``coacd``
        package; falls back to a single hull if it is missing.

        A single hull fills in a concave part, so a cavity becomes solid and
        nothing fits into it (this is what stops a gripper from closing on an
        object). Decomposition costs seconds per unique mesh (cached across links
        that share it) and adds many PhysX shapes, so ``None`` is the default and
        near-convex links are skipped even under ``True``.
    coacd_params : dict or None
        Parameters forwarded to
        :func:`skrobot.utils.convex_decomposition.convex_decomposition`
        (``threshold``, ``max_convex_hull``, ``quality``, ...) for the
        decomposed links. Defaults to a tight fit suitable for gripper cups;
        pass ``{'quality': 'balanced'}`` for a coarser, faster result.
    effort_limits : bool
        Cap each joint drive's force at the URDF ``<limit effort>`` (default). A
        joint whose effort is missing or 0 stays uncapped. Warns when the effort
        cannot hold the links the joint carries.
    velocity_limits : bool
        Cap each joint's speed at the URDF ``<limit velocity>`` (default). A joint
        whose velocity is missing or 0 stays uncapped.
    mimic : bool
        Couple each URDF ``<mimic>`` joint to the joint it follows, with PhysX's
        mimic joint (default): it gets no drive, and its home position follows
        from the reference joint's. If False, mimic joints are independent joints
        held by their own drives.
    mimic_natural_frequency : float
        Stiffness of the mimic coupling, as the ``naturalFrequency`` of PhysX's
        mimic joint. 0 (default) is a rigid coupling, which is what the URDF
        describes. A positive value is a critically damped spring that yields
        to contacts, at the price of the joints drifting off their ratio.
    """
    from pxr import Gf
    from pxr import Sdf
    from pxr import Usd
    from pxr import UsdGeom
    from pxr import UsdPhysics
    from pxr import Vt

    from skrobot.utils.urdf import URDF

    home_positions = dict(home_positions or {})
    if coacd_params is None:
        # tight enough that a gripper's concave cup is not filled in
        coacd_params = {'threshold': 0.05, 'max_convex_hull': 32,
                                    'preprocess_resolution': 50,
                                    'mcts_iterations': 150}

    if isinstance(urdf, str):
        urdf = URDF.load(urdf)

    if mimic_natural_frequency < 0.0:
        raise ValueError('mimic_natural_frequency must be 0 or positive, got {}'
                         .format(mimic_natural_frequency))
    couplings = _mimic_couplings(urdf) if mimic else {}
    for name, (reference, multiplier, offset) in couplings.items():
        follows = multiplier * float(home_positions.get(reference, 0.0)) + offset
        if abs(home_positions.get(name, follows) - follows) > 1e-6:
            warnings.warn(
                'home position {} of mimic joint "{}" is ignored: it follows "{}", '
                'which puts it at {}.'.format(
                    home_positions[name], name, reference, follows),
                RuntimeWarning, stacklevel=2)
        home_positions[name] = follows

    # Links are posed at the home configuration, so the file opens (and renders
    # without simulating) in the pose its drives hold, not at all-zero joints.
    world = _fk_at(urdf, home_positions)

    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/physicsScene"))
    g = np.asarray(gravity, dtype=float)
    n = np.linalg.norm(g)
    if n > 0:
        scene.CreateGravityDirectionAttr(Gf.Vec3f(*(g / n)))
        scene.CreateGravityMagnitudeAttr(float(n))

    root = UsdGeom.Xform.Define(stage, Sdf.Path("/robot"))
    # The robot is the stage's defaultPrim, so the file can be referenced (or
    # payloaded) from another stage without naming a prim path; without one such
    # a reference resolves to nothing.
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    # PhysxArticulationAPI lives in the Omniverse physx schema, absent from pip
    # usd-core. AddAppliedSchema registers the API by name (no type needed) so
    # PhysX actually honors enabledSelfCollisions; authoring the raw attribute
    # alone is silently ignored.
    root.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    root.GetPrim().CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool
    ).Set(bool(self_collision))

    # Prim names: sanitize_name maps distinct URDF names (``a.b``, ``a_b``) to
    # the same prim, which would silently merge two links (or joints) into
    # one; the names under /robot that are not links are kept free too.
    planar = mobile_base and not floating_base
    link_prim = unique_sanitized_names(
        [link.name for link in urdf.links],
        reserved=("joints", _LOOKS_PATH.rsplit("/", 1)[-1])
        + (_PLANAR_BASE_LINKS if planar else ()))
    joint_prim = unique_sanitized_names(
        [joint.name for joint in urdf.joints], reserved=_BASE_JOINTS)

    link_path = {}
    if decompose_links and decompose_links is not True:
        link_names = [link.name for link in urdf.links]
        unmatched_patterns = [
            pat for pat in decompose_links
            if not any(pat in link_name for link_name in link_names)
        ]
        if unmatched_patterns:
            # Link-name patterns are easy to confuse with similarly named
            # joints; show available links so a typo can be fixed in one edit.
            # Truncate the list so the warning stays readable: a manipulator
            # has on the order of ten links and fits, while a humanoid has
            # enough to bury the patterns that actually failed.
            max_link_names = 16
            shown_link_names = ", ".join(link_names[:max_link_names])
            if len(link_names) > max_link_names:
                shown_link_names += ", ... ({} total)".format(len(link_names))
            warnings.warn(
                "decompose_links pattern(s) matched no link names: {}. "
                "Available link names: {}".format(
                    list(unmatched_patterns), shown_link_names),
                RuntimeWarning, stacklevel=2)

    for link in urdf.links:
        path = Sdf.Path("/robot/" + link_prim[link.name])
        link_path[link.name] = path
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTransformOp().Set(_mat_to_gf(None, world.get(link.name, np.eye(4))))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())

        inertial = getattr(link, "inertial", None)
        mapi = UsdPhysics.MassAPI.Apply(xf.GetPrim())
        if inertial is not None and getattr(inertial, "mass", 0.0):
            mesh_inertia = None
            mesh_inertia_reason = None
            placeholder = recompute_inertia and _is_placeholder_inertia(inertial)
            if placeholder:
                mesh_inertia, mesh_inertia_reason = _inertia_from_mesh(
                    link, inertial.mass, return_reason=True)
            if mesh_inertia is not None:
                mass, com, diag, axes = mesh_inertia
            else:
                if placeholder and mesh_inertia_reason not in (
                        None, _NO_MESH_INERTIA_REASON):
                    warnings.warn(
                        'recompute_inertia=True was requested for link "{}", '
                        'but mesh-based inertia recomputation failed ({}); '
                        'the exporter used the URDF inertia instead. If that '
                        'URDF inertia is a placeholder, drive stability and '
                        'gravity response can be physically wrong.'.format(
                            link.name, mesh_inertia_reason),
                        RuntimeWarning, stacklevel=2)
                mass, com, diag, axes = _regularized_inertia(inertial)
            if inertia_floor > 0.0:
                diag = np.maximum(np.asarray(diag, dtype=float), inertia_floor)
            mapi.CreateMassAttr(mass)
            mapi.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in com]))
            mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in diag]))
            mapi.CreatePrincipalAxesAttr(_quat_wxyz(None, axes))
        else:
            # Massless URDF frames (base_footprint, sensor/optical frames) still
            # get a RigidBodyAPI as articulation links. PhysX must NOT be left to
            # auto-compute their mass -- with no collider it yields a negative
            # mass and NaNs the whole reduced-coordinate articulation. Author a
            # tiny positive mass + isotropic inertia floor so they are inert but
            # valid dynamic bodies.
            _mif = max(_MASSLESS_INERTIA_FLOOR, inertia_floor)
            mapi.CreateMassAttr(_MASSLESS_FLOOR_KG)
            mapi.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
            mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(_mif, _mif, _mif))
            mapi.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        if decompose_links is True:
            _decompose = "auto"      # decide per link by concavity (in _emit_one)
        elif decompose_links:
            _decompose = "force" if any(pat in link.name
                                        for pat in decompose_links) else False
        else:
            _decompose = False
        _emit_geoms(stage, UsdGeom, UsdPhysics, Gf, Vt, path, link,
                    decompose=_decompose, coacd_params=coacd_params)

    base = link_path[urdf.base_link.name]
    if mobile_base and not floating_base:
        # Planar mobile base: world -(X)-> px -(Y)-> py -(yaw)-> base, so the
        # robot can drive around the floor holonomically (matches the mecanum
        # base) while still being a proper articulation. Two massless dummy links
        # carry the X and Y prismatic DOFs; the yaw revolute closes onto base.
        # The three joints are named base_x_joint / base_y_joint / base_yaw_joint
        # and are position-driven, so a driver node can command them via
        # /joint_command and read them back for odom.
        # base_anchor is FIXED to the world so the articulation is fixed-base and
        # all three planar joints are INTERNAL (a prismatic/revolute joint whose
        # body0 is the world is the articulation's root joint, which PhysX does
        # not expose as a controllable/reported DOF -- so the anchor is required).
        for dummy in _PLANAR_BASE_LINKS:
            dpath = Sdf.Path("/robot/" + dummy)
            dxf = UsdGeom.Xform.Define(stage, dpath)
            dxf.AddTransformOp().Set(_mat_to_gf(None, np.eye(4)))
            UsdPhysics.RigidBodyAPI.Apply(dxf.GetPrim())
            dm = UsdPhysics.MassAPI.Apply(dxf.GetPrim())
            dm.CreateMassAttr(_MASSLESS_FLOOR_KG)
            dm.CreateDiagonalInertiaAttr(Gf.Vec3f(_MASSLESS_INERTIA_FLOOR,
                                                  _MASSLESS_INERTIA_FLOOR,
                                                  _MASSLESS_INERTIA_FLOOR))
            link_path[dummy] = dpath
        anchor_fix = UsdPhysics.FixedJoint.Define(
            stage, Sdf.Path("/robot/joints/base_anchor_fixed"))
        anchor_fix.CreateBody1Rel().SetTargets([link_path["base_anchor"]])
        _emit_planar_joint(stage, UsdPhysics, Gf, Sdf, "base_x_joint", "prismatic",
                           "X", link_path["base_anchor"], link_path["base_planar_x"],
                           base_drive_stiffness, base_drive_damping,
                           limit=base_limit)
        _emit_planar_joint(stage, UsdPhysics, Gf, Sdf, "base_y_joint", "prismatic",
                           "Y", link_path["base_planar_x"], link_path["base_planar_y"],
                           base_drive_stiffness, base_drive_damping,
                           limit=base_limit)
        _emit_planar_joint(stage, UsdPhysics, Gf, Sdf, "base_yaw_joint", "revolute",
                           "Z", link_path["base_planar_y"], base,
                           base_drive_stiffness, base_drive_damping, limit=None)
    elif not floating_base:
        # fixed base: weld base_link to the world
        fj = UsdPhysics.FixedJoint.Define(stage, Sdf.Path("/robot/joints/base_fixed"))
        fj.CreateBody1Rel().SetTargets([base])

    # Per-joint drive gains sized to each joint's worst-case gravity torque, so a
    # joint carrying a whole arm gets proportionally more stiffness than a wrist
    # joint (a single global stiffness makes the loaded joints sag under gravity).
    # Stiffness scales with tau relative to a reference (a lightly-loaded joint
    # keeps the baseline), so every driven joint holds with about the same small
    # error; damping scales with it to keep the baseline damping ratio.
    joint_gain = {}
    tau = _worstcase_gravity_torque(urdf, home_positions, gravity)
    if effort_limits:
        weak = ['{} ({:.3g} < {:.3g})'.format(joint.name, effort, tau[joint.name])
                for joint in urdf.joints
                for effort in [_positive_limit(joint, "effort")]
                if effort is not None and joint.name not in couplings
                and effort < tau.get(joint.name, 0.0)]
        if weak:
            warnings.warn(
                'The URDF effort limit of these joints is below the worst-case '
                'gravity load of the links they carry, so they can sag or fall '
                '[N m or N]: {}. Correct <limit effort> in the URDF, or pass '
                'effort_limits=False (--no-effort-limits).'.format(', '.join(weak)),
                RuntimeWarning, stacklevel=2)
        strong = _strong_grips(urdf, couplings)
        if strong:
            warnings.warn(
                'The effort limits of these joints let each finger they move press '
                'with a large force: {}. If the fingers sink into what they grasp, '
                'use a smaller physics time step or lower the drive\'s maxForce.'
                .format(', '.join('{} ({:.0f} N)'.format(name, force)
                                  for name, force in strong.items())),
                RuntimeWarning, stacklevel=2)
    if auto_gain:
        loaded = sorted(v for v in tau.values() if v > 1e-9)
        tau_ref = float(np.percentile(loaded, gain_ref_percentile)) if loaded else 1.0
        tau_ref = max(tau_ref, 1e-9)
        for name, t in tau.items():
            scale = min(float(gain_max_scale), max(1.0, t / tau_ref))
            joint_gain[name] = (drive_stiffness * scale, drive_damping * scale)

    joints = {joint.name: joint for joint in urdf.joints}
    references = {reference for reference, _, _ in couplings.values()}
    for joint in urdf.joints:
        stiff, damp = joint_gain.get(joint.name, (drive_stiffness, drive_damping))
        joint_armature = armature or 0.0
        if joint.name in references and joint.joint_type != "prismatic":
            joint_armature = max(joint_armature, _MIMIC_REFERENCE_ARMATURE)
        coupling = None
        if joint.name in couplings:
            reference, multiplier, offset = couplings[joint.name]
            coupling = (Sdf.Path("/robot/joints/" + joint_prim[reference]),
                        joints[reference].joint_type != "prismatic",
                        multiplier, offset, float(mimic_natural_frequency))
        _emit_joint(stage, UsdPhysics, Gf, Sdf, joint, joint_prim[joint.name],
                    link_path, stiff, damp,
                    float(home_positions.get(joint.name, 0.0)),
                    armature=joint_armature,
                    max_force=_positive_limit(joint, "effort")
                    if effort_limits else None,
                    max_velocity=_positive_limit(joint, "velocity")
                    if velocity_limits else None,
                    coupling=coupling)

    stage.GetRootLayer().Save()
    return stage


def _is_gltf(mesh_geometry):
    """Whether a URDF Mesh geometry was loaded from a glTF file (.glb/.gltf),
    whose colours are linear rather than sRGB."""
    filename = getattr(mesh_geometry, "filename", None) or ""
    return os.path.splitext(str(filename))[1].lower() in (".glb", ".gltf")


def _srgb_to_linear(c):
    """sRGB channel (0..1) -> linear. USD displayColor is a linear albedo."""
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


_COACD_CACHE = {}


def _hull_inflation(all_pts, all_idx):
    """Ratio of a mesh's single convex hull volume to its own volume.

    ~1 for a convex link; large for a concave one (a cup, a C-shape). Used by
    decompose="auto" to decompose only the links that are actually concave.
    Returns 1.0 if trimesh is unavailable or the mesh is degenerate.
    """
    try:
        import trimesh as _tm
        m = _tm.Trimesh(vertices=np.asarray(all_pts, dtype=float),
                        faces=np.asarray(all_idx, dtype=int).reshape(-1, 3),
                        process=False)
        if m.volume <= 1e-12:
            return 1.0
        return float(m.convex_hull.volume / m.volume)
    except Exception:  # noqa: BLE001
        return 1.0


def _warn_hull_fallback(reason):
    """Warn that a requested convex decomposition silently degraded to a hull.

    Parameters
    ----------
    reason : str
        Why the decomposition did not run, phrased for the caller.
    """
    warnings.warn(
        'convex decomposition was requested for this link but did not run '
        '({}); the collider falls back to a SINGLE CONVEX HULL. A hull fills '
        'every cavity, so a room, shell or gripper becomes a solid block that '
        'nothing can enter or grasp.'.format(reason),
        RuntimeWarning, stacklevel=3)


def _coacd_parts(all_pts, all_counts, all_idx, coacd_params):
    """Convex-decompose a collision mesh with CoACD via
    :func:`skrobot.utils.convex_decomposition.convex_decomposition`; return each
    part as (points, faces) ready to author as a convex collider.

    A single convex hull fills in a concave part, so any cavity becomes solid.

    Returns None (caller falls back to a single hull) if the mesh is not
    triangles or CoACD is unavailable. Every such path warns first: silently
    authoring a hull where a decomposition was asked for produces a collider
    that is wrong in a way nothing downstream can detect. Results are cached on
    the mesh contents and parameters, since one mesh file is often reused
    across links.
    """
    import hashlib

    if any(int(c) != 3 for c in all_counts):
        # convex_decomposition needs a triangle mesh
        _warn_hull_fallback('the collision mesh is not triangulated')
        return None
    if not is_coacd_available():
        _warn_hull_fallback(
            "the optional 'coacd' package is not installed -- "
            'install it with: pip install coacd')
        return None
    import trimesh as _tm

    verts = np.asarray(all_pts, dtype=float)
    faces = np.asarray(all_idx, dtype=int).reshape(-1, 3)
    key = (hashlib.md5(verts.tobytes()).hexdigest(),
           hashlib.md5(faces.tobytes()).hexdigest(),
           tuple(sorted((coacd_params or {}).items())))
    if key in _COACD_CACHE:
        cached = _COACD_CACHE[key]
        if cached is None:
            _warn_hull_fallback('CoACD already failed on this mesh')
        return cached

    try:
        parts = convex_decomposition(
            _tm.Trimesh(vertices=verts, faces=faces, process=False),
            **(coacd_params or {}))
    except Exception as e:  # noqa: BLE001
        _COACD_CACHE[key] = None
        _warn_hull_fallback('CoACD raised {}: {}'.format(
            type(e).__name__, e))
        return None

    # convex_decomposition already returns watertight convex hulls
    out = [(p.vertices.tolist(), np.asarray(p.faces, dtype=int))
           for p in parts if p.is_watertight and len(p.vertices) >= 4]
    if not out:
        _warn_hull_fallback(
            'CoACD returned no usable watertight convex parts')
        out = None
    _COACD_CACHE[key] = out
    return out


def _emit_geoms(stage, UsdGeom, UsdPhysics, Gf, Vt, link_path, link,
                decompose=False, coacd_params=None):
    for i, vis in enumerate(getattr(link, "visuals", []) or []):
        _emit_one(stage, UsdGeom, UsdPhysics, Gf, Vt, link_path, vis, i,
                  collision=False, link_name=link.name)
    for i, col in enumerate(getattr(link, "collisions", []) or []):
        _emit_one(stage, UsdGeom, UsdPhysics, Gf, Vt, link_path, col, i,
                  collision=True, decompose=decompose,
                  coacd_params=coacd_params, link_name=link.name)


def _visual_rgb(vc):
    """Return visual colour from URDF material as linear RGB, or None."""
    _mat = getattr(vc, "material", None)
    _col = getattr(_mat, "color", None) if _mat is not None else None
    if _col is None or len(_col) < 3:
        return None
    return [_srgb_to_linear(float(c)) for c in _col[:3]]


SOURCE_MESH_KEY = "skrobot:sourceMesh"


def _record_source_mesh(prim, mesh_geometry):
    """Keep the URDF ``<mesh filename>`` (as written, e.g. ``package://...``) in
    the prim's customData under :data:`SOURCE_MESH_KEY`: prim names are only
    ``visual_<i>_<sub>``, so without it a downstream tool cannot tell which mesh
    a prim came from (to rebind a material or swap the geometry)."""
    filename = getattr(mesh_geometry, "filename", None)
    if filename:
        prim.SetCustomDataByKey(SOURCE_MESH_KEY, str(filename))


def _emit_one(stage, UsdGeom, UsdPhysics, Gf, Vt, link_path, vc, index, collision,
              decompose=False, coacd_params=None, link_name=None):
    geom = getattr(vc, "geometry", None)
    if geom is None:
        return
    origin = np.asarray(getattr(vc, "origin", np.eye(4)), dtype=float)

    if getattr(geom, "mesh", None) is None:
        prim_name = "{}_{}".format("collision" if collision else "visual", index)
        prim_path = link_path.AppendChild(prim_name)
        prim = None
        kind = "unknown"

        if getattr(geom, "box", None) is not None:
            kind = "box"
            # URDF box sizes are full XYZ extents; emit a unit USD cube and
            # bake non-uniform scaling into the local transform.
            box = geom.box
            prim = UsdGeom.Cube.Define(stage, prim_path)
            prim.CreateSizeAttr(1.0)
            xfm = origin.copy()
            xfm[:3, :3] = xfm[:3, :3] @ np.diag(np.asarray(box.size, dtype=float))
            prim.AddTransformOp().Set(_mat_to_gf(None, xfm))
        elif getattr(geom, "cylinder", None) is not None:
            kind = "cylinder"
            cyl = geom.cylinder
            prim = UsdGeom.Cylinder.Define(stage, prim_path)
            prim.CreateRadiusAttr(float(cyl.radius))
            prim.CreateHeightAttr(float(cyl.length))
            prim.CreateAxisAttr(UsdGeom.Tokens.z)
            prim.AddTransformOp().Set(_mat_to_gf(None, origin))
        elif getattr(geom, "sphere", None) is not None:
            kind = "sphere"
            sph = geom.sphere
            prim = UsdGeom.Sphere.Define(stage, prim_path)
            prim.CreateRadiusAttr(float(sph.radius))
            prim.AddTransformOp().Set(_mat_to_gf(None, origin))

        if prim is None:
            warnings.warn(
                'link "{}" has URDF {} primitive "{}"; this primitive type is '
                'not yet supported by the USD exporter and was omitted.'.format(
                    link_name or str(link_path).split("/")[-1],
                    "collision" if collision else "visual", kind),
                RuntimeWarning, stacklevel=2)
            return

        if collision:
            UsdGeom.Imageable(prim.GetPrim()).MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
        else:
            urdf_rgb = _visual_rgb(vc)
            if urdf_rgb is not None:
                dc = UsdGeom.Gprim(prim.GetPrim()).CreateDisplayColorPrimvar(
                    UsdGeom.Tokens.constant)
                dc.Set(Vt.Vec3fArray([Gf.Vec3f(*urdf_rgb)]))
        return

    submeshes = list(_submesh_geometry(geom.mesh))
    gltf = _is_gltf(geom.mesh)

    if collision:
        # ONE convex hull per collision element. PhysX's convex cooker only uses
        # the point cloud, so concatenate all submeshes into a single hull:
        # a hull per visual submesh produces degenerate slivers whose AABBs trip
        # the PhysX broadphase ("Illegal BroadPhaseUpdateData") and NaN the
        # articulation.
        # Drop stray/degenerate far-outlier submeshes before hulling: some URDFs
        # ship a submesh placed metres from the link frame, which
        # would make a huge degenerate convex hull that NaNs the articulation.
        if len(submeshes) > 1:
            cents = [np.mean(np.asarray(pts, dtype=float), axis=0)
                     if pts else np.zeros(3) for pts, _, _, _, _, _, _ in submeshes]
            med = np.median(np.array(cents), axis=0)
            dist = [float(np.linalg.norm(c - med)) for c in cents]
            threshold = max(0.15, 3.0 * float(np.median(dist)))
            submeshes = [sm for sm, d in zip(submeshes, dist) if d <= threshold] or submeshes
        all_pts = []
        all_counts = []
        all_idx = []
        offset = 0
        for pts, counts, idx, _rgb, _pbr, _tex, _own in submeshes:
            all_pts.extend(pts)
            all_counts.extend(counts)
            all_idx.extend(int(j) + offset for j in idx)
            offset += len(pts)
        if len(all_pts) < 4:
            return  # cannot form a 3D convex hull

        def _emit_convex(path_name, pts, counts, idx):
            p = link_path.AppendChild(path_name)
            mesh = UsdGeom.Mesh.Define(stage, p)
            mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in pts]))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
            mesh.AddTransformOp().Set(_mat_to_gf(None, origin))
            _record_source_mesh(mesh.GetPrim(), geom.mesh)
            UsdGeom.Imageable(mesh).MakeInvisible()  # collider is not rendered
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            mc = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
            mc.CreateApproximationAttr(UsdPhysics.Tokens.convexHull)

        # Each part becomes its own convexHull collider; PhysX unions the
        # shapes on the link. Under decompose="auto", only decompose when the
        # single hull is measurably bigger than the true mesh (i.e. concave).
        _do_decompose = decompose == "force" or (
            decompose == "auto" and _hull_inflation(all_pts, all_idx)
            >= _DECOMPOSE_RATIO)
        if _do_decompose:
            parts = _coacd_parts(all_pts, all_counts, all_idx, coacd_params)
            if parts:
                for k, (pts_k, faces_k) in enumerate(parts):
                    _emit_convex("collision_{}_part_{}".format(index, k),
                                 pts_k, [3] * len(faces_k),
                                 faces_k.flatten().tolist())
                return

        # Reduce to an ACTUAL convex hull (a few clean vertices) instead of
        # handing PhysX the raw, dense, non-watertight point soup: dense or
        # degenerate input cooks into a bad hull that destabilises the
        # articulation.
        try:
            import trimesh as _tm
            _hull = _tm.Trimesh(vertices=np.asarray(all_pts, dtype=float)).convex_hull
            if _hull.is_watertight and len(_hull.vertices) >= 4:
                all_pts = _hull.vertices.tolist()
                _hf = np.asarray(_hull.faces, dtype=int)
                all_counts = [3] * len(_hf)
                all_idx = _hf.flatten().tolist()
        except Exception:  # noqa: BLE001
            pass
        _emit_convex("collision_{}".format(index), all_pts, all_counts, all_idx)
        return

    # The URDF's <material> on a visual colours only the sub-meshes that have
    # no colour of their own (a bare STL, an uncoloured OBJ); a mesh's own
    # vertex colours, material or texture win, as in RViz and RobotModel.
    # displayColor is consumed as a LINEAR albedo while URDF rgba is written as
    # an sRGB display colour, so it must be converted or the hue shifts: 0.5 sRGB
    # is only 0.214 linear.
    visual_rgb = _visual_rgb(vc)

    for sub_i, (pts, counts, idx, rgb, pbr, tex, own) in enumerate(submeshes):
        p = link_path.AppendChild("visual_{}_{}".format(index, sub_i))
        mesh = UsdGeom.Mesh.Define(stage, p)
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in pts]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
        mesh.AddTransformOp().Set(_mat_to_gf(None, origin))
        _record_source_mesh(mesh.GetPrim(), geom.mesh)
        urdf_rgb = None if own else visual_rgb
        lin = None
        if urdf_rgb is not None:
            dc = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant)
            dc.Set(Vt.Vec3fArray([Gf.Vec3f(*urdf_rgb)]))
            lin = np.asarray([urdf_rgb], dtype=float)
        elif rgb is not None:
            # COLLADA diffuse and OBJ Kd are sRGB display colours like the URDF
            # ones, so they are linearised the same way. glTF's baseColorFactor
            # and COLOR_0 are linear already (glTF 2.0 spec, "baseColorFactor":
            # "linear multipliers"; "COLOR_n": "vertex color linear multiplier")
            # and are taken as they are.
            lin = np.asarray(rgb, dtype=float)
            if not gltf:
                lin = np.where(lin <= 0.04045, lin / 12.92,
                               ((lin + 0.055) / 1.055) ** 2.4)
            dc = mesh.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.vertex if len(rgb) == len(pts)
                else UsdGeom.Tokens.constant)
            dc.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in lin.tolist()]))
        texture = None
        if tex is not None and urdf_rgb is None:
            # a textured mesh has its own colour, so no URDF colour reached it
            from pxr import Sdf
            uv, image = tex
            st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray([Gf.Vec2f(*q) for q in uv.tolist()]))
            texture = _write_texture(stage, image)
            if pbr is None:
                pbr = (0.0, 0.5, None)
        if pbr is not None:
            # displayColor alone renders as a dielectric in RTX; the glTF
            # metallic / roughness only reach the renderer through a bound
            # UsdPreviewSurface, with the (one) colour as its diffuseColor
            # (or the texture, when there is one).
            diffuse = (np.mean(lin, axis=0).tolist() if lin is not None
                       else [0.75, 0.75, 0.75])
            material = _preview_surface(stage, diffuse, pbr, texture)
            from pxr import UsdShade
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


_LOOKS_PATH = "/robot/Looks"


def _write_texture(stage, image):
    """Save a texture image under ``textures/`` beside the stage's file; return
    its path relative to the stage. Named by content, so a texture shared by
    several meshes is written once."""
    import hashlib
    import io
    import os

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()
    name = "tex_{}.png".format(hashlib.md5(data).hexdigest()[:12])
    folder = os.path.join(
        os.path.dirname(os.path.abspath(stage.GetRootLayer().realPath)),
        "textures")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return "./textures/" + name


def _preview_surface(stage, diffuse_rgb, pbr, texture=None):
    """A ``UsdPreviewSurface`` material under ``/robot/Looks`` for a linear
    diffuse colour and ``(metallic, roughness, name)``; one prim per distinct
    combination, reused across meshes (a frame of forty aluminium extrusions
    gets one material, not forty). With ``texture`` (a path relative to the
    stage), the diffuse colour comes from that image through the mesh's
    ``st`` UVs instead."""
    from pxr import Gf
    from pxr import Sdf
    from pxr import UsdGeom
    from pxr import UsdShade

    metallic, roughness, name = pbr
    key = "{}_{:02x}{:02x}{:02x}_m{:02d}_r{:02d}".format(
        sanitize_name(name) if name else "material",
        *[int(round(min(max(c, 0.0), 1.0) * 255)) for c in diffuse_rgb[:3]],
        int(round(metallic * 99)), int(round(roughness * 99)))
    if texture is not None:
        key += "_" + texture.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    path = Sdf.Path(_LOOKS_PATH).AppendChild(key)
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return UsdShade.Material(prim)
    if not stage.GetPrimAtPath(_LOOKS_PATH).IsValid():
        UsdGeom.Scope.Define(stage, Sdf.Path(_LOOKS_PATH))
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*[float(c) for c in diffuse_rgb[:3]]))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
    if texture is not None:
        reader = UsdShade.Shader.Define(stage, path.AppendChild("st_reader"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        image = UsdShade.Shader.Define(stage, path.AppendChild("diffuse_texture"))
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        # glTF's sampler repeats unless it says otherwise, and UVs past 0..1 mean tiling
        image.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        image.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result")
        image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.GetInput("diffuseColor").ConnectToSource(
            image.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), "surface")
    return material


def _emit_joint(stage, UsdPhysics, Gf, Sdf, joint, prim_name, link_path,
                stiffness, damping, home=0.0, armature=0.0, max_force=None,
                max_velocity=None, coupling=None):
    """Emit one URDF joint. ``max_force`` [N m, N] and ``max_velocity`` [rad/s,
    m/s] cap it when given. ``coupling`` = (reference joint path, whether that
    joint is angular, multiplier, offset, natural frequency) makes it a mimic joint, without a drive."""
    if joint.parent not in link_path or joint.child not in link_path:
        return
    jtype = joint.joint_type
    jpath = Sdf.Path("/robot/joints/" + prim_name)
    origin = np.asarray(joint.origin, dtype=float)
    pos0 = origin[:3, 3]
    align = _align_z_to(getattr(joint, "axis", [0, 0, 1]))
    rot0 = origin[:3, :3] @ align

    if jtype == "fixed":
        j = UsdPhysics.FixedJoint.Define(stage, jpath)
        j.CreateBody0Rel().SetTargets([link_path[joint.parent]])
        j.CreateBody1Rel().SetTargets([link_path[joint.child]])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos0]))
        j.CreateLocalRot0Attr(_quat_wxyz(None, origin[:3, :3]))
        return
    if jtype in ("revolute", "continuous"):
        j = UsdPhysics.RevoluteJoint.Define(stage, jpath)
        angular = True
    elif jtype == "prismatic":
        j = UsdPhysics.PrismaticJoint.Define(stage, jpath)
        angular = False
    else:
        warnings.warn(
            'joint "{}" has unsupported URDF type "{}"; exported as a fixed '
            'weld. This removes that DOF, so robot kinematics and contact can '
            'be physically wrong.'.format(joint.name, jtype),
            RuntimeWarning, stacklevel=2)
        j = UsdPhysics.FixedJoint.Define(stage, jpath)
        j.CreateBody0Rel().SetTargets([link_path[joint.parent]])
        j.CreateBody1Rel().SetTargets([link_path[joint.child]])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos0]))
        j.CreateLocalRot0Attr(_quat_wxyz(None, origin[:3, :3]))
        return

    j.CreateBody0Rel().SetTargets([link_path[joint.parent]])
    j.CreateBody1Rel().SetTargets([link_path[joint.child]])
    j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos0]))
    j.CreateLocalRot0Attr(_quat_wxyz(None, rot0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot1Attr(_quat_wxyz(None, align))
    j.CreateAxisAttr(UsdPhysics.Tokens.z)

    limit = getattr(joint, "limit", None)
    if jtype != "continuous" and limit is not None and \
            limit.lower is not None and limit.upper is not None:
        if angular:
            j.CreateLowerLimitAttr(float(np.degrees(limit.lower)))
            j.CreateUpperLimitAttr(float(np.degrees(limit.upper)))
        else:
            j.CreateLowerLimitAttr(float(limit.lower))
            j.CreateUpperLimitAttr(float(limit.upper))

    # targetPosition and the limits are in DEGREES for angular drives.
    target = float(np.degrees(home)) if angular else float(home)
    if coupling is None:
        # Position drive holding the home configuration.
        drive = UsdPhysics.DriveAPI.Apply(
            j.GetPrim(), "angular" if angular else "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(float(stiffness))
        drive.CreateDampingAttr(float(damping))
        drive.CreateTargetPositionAttr(target)
        if max_force is not None:
            drive.CreateMaxForceAttr(float(max_force))
    else:
        _emit_mimic(j.GetPrim(), Sdf, angular, *coupling)
    # The joint starts where its drive holds it, matching the link poses the
    # stage is written in. PhysicsJointStateAPI is a PhysX schema absent from
    # pip usd-core, so it is applied by name (as PhysxArticulationAPI above);
    # its position is in the drive's units, degrees for an angular joint.
    instance = "angular" if angular else "linear"
    j.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:" + instance)
    j.GetPrim().CreateAttribute(
        "state:{}:physics:position".format(instance),
        Sdf.ValueTypeNames.Float).Set(target)
    j.GetPrim().CreateAttribute(
        "state:{}:physics:velocity".format(instance),
        Sdf.ValueTypeNames.Float).Set(0.0)

    # Joint armature (reflected motor/rotor inertia) is summed into the
    # joint-space inertia. It is essential for stable position drives on light
    # links: without it the articulation solver is ill-conditioned and drives
    # sag under gravity regardless of stiffness (this is what the shipped robots
    # -- e.g. Franka -- set and hand-authored URDFs omit).
    if armature > 0.0 or max_velocity is not None:
        j.GetPrim().AddAppliedSchema("PhysxJointAPI")
    if max_velocity is not None:
        # degrees per second for an angular joint
        j.GetPrim().CreateAttribute(
            "physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(
                float(np.degrees(max_velocity)) if angular else float(max_velocity))
    if armature > 0.0:
        j.GetPrim().CreateAttribute(
            "physxJoint:armature", Sdf.ValueTypeNames.Float).Set(float(armature))


def _emit_mimic(prim, Sdf, angular, reference_path, reference_angular,
                multiplier, offset, natural_frequency):
    """Couple the joint to the one at ``reference_path`` with PhysxMimicJointAPI.

    PhysX enforces ``q + gearing * q_reference + offset = 0`` with each angular
    joint in degrees, so a ratio between an angular and a linear joint carries the
    unit conversion. The schema is absent from pip usd-core, so it is applied by
    name; its instance is the joint axis, Z for every joint written here."""
    scale = float(np.degrees(1.0)) if angular else 1.0
    reference_scale = float(np.degrees(1.0)) if reference_angular else 1.0
    prim.AddAppliedSchema("PhysxMimicJointAPI:rotZ")
    prefix = "physxMimicJoint:rotZ:"
    prim.CreateRelationship(prefix + "referenceJoint").SetTargets([reference_path])
    prim.CreateAttribute(
        prefix + "referenceJointAxis", Sdf.ValueTypeNames.Token).Set("rotZ")
    for name, value in (
            ("gearing", -multiplier * scale / reference_scale),
            ("offset", -offset * scale),
            ("naturalFrequency", natural_frequency),
            ("dampingRatio", 1.0 if natural_frequency > 0.0 else 0.0)):
        prim.CreateAttribute(
            prefix + name, Sdf.ValueTypeNames.Float).Set(float(value))


def _emit_planar_joint(stage, UsdPhysics, Gf, Sdf, name, kind, axis, parent, child,
                       stiffness, damping, limit):
    """Emit one world-axis-aligned prismatic/revolute joint for the planar mobile
    base, position-driven to 0. ``parent`` None means body0 = world."""
    jpath = Sdf.Path("/robot/joints/" + name)
    if kind == "prismatic":
        j = UsdPhysics.PrismaticJoint.Define(stage, jpath)
        angular = False
    else:
        j = UsdPhysics.RevoluteJoint.Define(stage, jpath)
        angular = True
    if parent is not None:
        j.CreateBody0Rel().SetTargets([parent])
    j.CreateBody1Rel().SetTargets([child])
    j.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateAxisAttr(getattr(UsdPhysics.Tokens, axis.lower()))
    if limit is not None:
        j.CreateLowerLimitAttr(-float(limit))
        j.CreateUpperLimitAttr(float(limit))
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular" if angular else "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(float(stiffness))
    drive.CreateDampingAttr(float(damping))
    drive.CreateTargetPositionAttr(0.0)

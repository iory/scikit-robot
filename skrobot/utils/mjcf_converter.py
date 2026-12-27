"""Convert a URDF into a MuJoCo MJCF model.

MuJoCo's own URDF importer is strict (it rejects empty ``<collision>`` geometry,
ignores ``mimic`` joints, and needs ``<mujoco>`` extension tags for actuators and
sensible defaults), so robots such as the JSK "jedy" fail to load directly. This
converter walks the *raw* parsed URDF (``skrobot.utils.urdf.URDF``, which retains
fixed joints, per-geometry origins, primitive shapes, mesh filenames+scale, and
mimic couplings) and emits a clean MJCF:

* URDF link tree -> MuJoCo ``<body>`` tree (a fixed joint simply produces a body
  with no ``<joint>``, i.e. a weld -- no collapsing needed).
* revolute/continuous -> ``hinge``, prismatic -> ``slide`` (limits -> range).
* planar -> two ``slide`` and a ``hinge``, floating -> three ``slide`` and
  three ``hinge``, in the joint's body, unlimited and unactuated: one MJCF
  joint per entry of the skrobot joint's value (see ``mjcf_joint_names``).
* URDF ``<inertial>`` -> MJCF ``<inertial ... fullinertia=...>``.
* box/cylinder/sphere primitives and meshes -> geoms; meshes exported to STL
  assets and referenced from ``<asset>``. A textured sub-mesh (an OBJ + MTL
  with ``map_Kd``, a textured glTF) is exported to OBJ with its texture
  coordinates instead, its image to PNG (the one format MuJoCo reads), and
  its visual geom gets a ``<material>`` with that ``<texture>``. Empty geometry is skipped, as is a
  sub-mesh MuJoCo cannot compile (fewer than 4 vertices); a flat sub-mesh that
  encloses no volume is marked ``inertia="shell"``.
* ``mimic`` -> ``<equality><joint polycoef=...>``. MuJoCo enforces an equality
  only through the constraint solver (``mj_step``); ``mj_forward`` on a qpos
  written by hand leaves the mimic joint where it was. Call
  :func:`apply_mimic_qpos` before ``mj_forward`` when using the model for
  kinematics or rendering.
* one ``<position>`` actuator per actuated (non-mimic) joint (optional).
* ``joint_damping='backemf'`` -> each joint's own ``effort / velocity``, so a
  robot built from several motor types is not damped as if it had one.
* ``home`` -> a ``home`` keyframe. A joint it does not name starts at the value
  of its range nearest to 0. ``qpos0`` stays the zero pose of the URDF, so a
  model with a range that leaves out 0 is to be started from the keyframe.
* ``home_base_height='auto'`` -> the home keyframe's base height measured from
  the emitted geometry, so the model rests on the floor.
* ``<compiler angle="radian">`` so radians match ROS.

Entry points: :func:`urdf_to_mjcf`, :func:`apply_mimic_qpos`.
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET

import numpy as np

from skrobot.coordinates.math import matrix2translation_quaternion_wxyz
from skrobot.coordinates.math import quaternion2matrix
from skrobot.model.joint import _plane_basis


logger = logging.getLogger(__name__)


def _fmt(values):
    return " ".join("{:.9g}".format(float(v)) for v in np.ravel(values))


# Half width of the range written for a URDF joint whose lower == upper.
# MuJoCo has no zero-width limit: ``range="a a"`` compiles as an unlimited
# joint and ``limited="true"`` with it is a compile error.  The bound is also
# scaled with |a| so that it survives the 9 significant digits of ``_fmt``.
ZERO_WIDTH_RANGE_HALF_WIDTH = 1e-6


def _position_range(joint):
    """MJCF ``(lower, upper)`` for a URDF joint's position limit, or None.

    None for a continuous joint and for a limit without both bounds (the
    joint is then unlimited).  A zero-width URDF range (``lower == upper``,
    a locked joint -- also what a revolute/prismatic joint without
    ``<limit>`` is loaded as) is widened symmetrically by
    :data:`ZERO_WIDTH_RANGE_HALF_WIDTH` so that MuJoCo keeps it limited at
    that position instead of letting it turn freely.
    """
    limit = getattr(joint, "limit", None)
    if joint.joint_type == "continuous" or limit is None \
            or limit.lower is None or limit.upper is None:
        return None
    lower, upper = float(limit.lower), float(limit.upper)
    if lower == upper:
        half = ZERO_WIDTH_RANGE_HALF_WIDTH * max(1.0, abs(lower))
        return lower - half, upper + half
    return lower, upper


class _MeshAssets:
    """Collects unique meshes, exports them to STL (OBJ when textured), and
    hands out asset names."""

    # MuJoCo's STL decoder rejects meshes with more than this many faces.
    MAX_FACES = 200000

    # MuJoCo's mesh compiler rejects three shapes a CAD export routinely
    # contains, none of which is a modelling mistake -- they are visual detail:
    #
    #   3 vertices      a COLLADA/glTF file split by material yields
    #                   single-triangle "sub-meshes"    -> dropped
    #   zero volume     a stamped part (servo horn, shim) is a sheet that
    #                   encloses nothing                -> inertia="shell"
    #   coplanar        a perfectly flat sheet has no convex hull, so MuJoCo
    #                   refuses it as a COLLISION geom  -> visual only
    #
    # Handling them here keeps one unusable sub-mesh from taking the whole
    # robot down with it at compile time.
    MIN_VERTICES = 4     # "Error: at least 4 vertices required"
    # "Error: mesh volume is too small ... Try setting inertia to shell".
    # MuJoCo's own floor is mjMINVAL (1e-15 m^3); 1e-12 m^3 is a 0.1 mm cube,
    # far below any real solid part, so this never mislabels a genuine solid.
    MIN_VOLUME = 1e-12
    # "Error: mesh ... has coplanar vertices, cannot compute convex hull".
    # Flatness is measured as the thinnest extent divided by the largest, so
    # the test scales with the part: below this the sheet has no thickness
    # qhull could work with.
    MIN_FLATNESS = 1e-6

    def __init__(self, mesh_dir):
        self.mesh_dir = mesh_dir
        self._by_id = {}      # id(trimesh) -> asset name
        self.entries = []     # (name, filename, scale, shell)
        # asset names MuJoCo will not accept on a collision geom (see
        # MIN_FLATNESS); they stay available as visual geoms.
        self.coplanar = set()
        # asset name -> the trimesh it was written from, so a caller can measure
        # the emitted geometry without re-reading the STLs. These are references
        # to meshes the URDF already holds, so the common path costs nothing.
        self.meshes = {}
        # asset name -> material name, for a textured sub-mesh
        self.materials = {}
        # (material name, texture name), and (texture name, PNG file name)
        self.material_entries = []
        self.texture_entries = []
        self._texture_by_id = {}  # id(PIL image) -> texture name
        # collision-only: run CoACD on collision meshes so MuJoCo gets accurate
        # convex parts instead of one coarse convex hull. Set by urdf_to_mjcf.
        self.convex_decompose = False
        # links whose collision meshes are decomposed even when
        # convex_decompose is off
        self.decompose_links = frozenset()
        self.coacd_quality = 'balanced'
        os.makedirs(mesh_dir, exist_ok=True)

    def _decimate(self, mesh):
        if len(mesh.faces) <= self.MAX_FACES:
            return mesh
        target = int(self.MAX_FACES * 0.9)
        try:  # quadric decimation (needs fast-simplification); best visual result
            simplified = mesh.simplify_quadric_decimation(face_count=target)
            if simplified is not None and len(simplified.faces) > 0:
                return simplified
        except Exception:
            pass
        try:  # guaranteed-valid fallback: convex hull (few faces)
            return mesh.convex_hull
        except Exception:
            return mesh

    @classmethod
    def _meshable(cls, mesh):
        """True if MuJoCo's mesh compiler can accept this sub-mesh at all."""
        # MuJoCo merges coincident vertices before counting, so count UNIQUE
        # positions: an unmerged sub-mesh (e.g. one triangle stored twice,
        # front and back -- 6 vertices, 3 distinct) otherwise slips through
        # and fails with "at least 4 vertices required".
        if len(mesh.faces) == 0:
            return False
        vertices = np.asarray(mesh.vertices, dtype=float)
        return len(np.unique(vertices, axis=0)) >= cls.MIN_VERTICES

    @classmethod
    def _is_shell(cls, mesh):
        """True if the mesh encloses no usable volume, so MuJoCo has to treat it
        as a surface (``inertia="shell"``) instead of a solid.

        A flat sheet is one whatever trimesh's volume says: the volume of an
        open surface is not zero but arbitrary (a wall's photo quad, two
        triangles, comes out at -6.5 m^3), and MuJoCo refuses it."""
        if cls._is_coplanar(mesh):
            return True
        try:
            # a zero-volume mesh is exactly the case being detected here, and
            # trimesh divides the first moment by that volume to get the centre
            # of mass -- so the 0/0 warning is expected, not a problem
            with np.errstate(divide="ignore", invalid="ignore"):
                volume = float(mesh.volume)
        except Exception:
            return True
        return not np.isfinite(volume) or abs(volume) < cls.MIN_VOLUME

    @classmethod
    def _is_coplanar(cls, mesh):
        """True if every vertex lies in one plane, so the mesh has no convex
        hull and MuJoCo cannot use it as a collision geom."""
        try:
            vertices = np.asarray(mesh.vertices, dtype=float)
            if len(vertices) < cls.MIN_VERTICES:
                return True
            # singular values of the centred vertices = the extent of the point
            # cloud along its three principal axes
            extents = np.linalg.svd(
                vertices - vertices.mean(axis=0), compute_uv=False)
            if extents[0] <= 0.0:
                return True
            return extents[-1] / extents[0] < cls.MIN_FLATNESS
        except Exception:
            return True

    def add(self, mesh_geometry):
        """Return a list of ``(asset_name, scale, rgba)`` -- one entry PER
        sub-mesh. A single URDF visual mesh (e.g. a .glb) often bundles several
        differently-coloured parts; emitting one geom per sub-mesh keeps those
        colours, since MuJoCo has only a single colour per geom."""
        import trimesh
        from trimesh.exchange.stl import export_stl

        submeshes = [m for m in (getattr(mesh_geometry, "meshes", None) or [])
                     if isinstance(m, trimesh.Trimesh) and self._meshable(m)]
        scale = getattr(mesh_geometry, "scale", None)
        base = os.path.splitext(os.path.basename(
            getattr(mesh_geometry, "filename", "") or "mesh"))[0]

        out = []
        for sub in submeshes:
            # colour from the ORIGINAL sub-mesh (decimation's convex-hull
            # fallback drops vertex colours); STL cannot carry it either.
            color = _submesh_rgba(sub)

            key = id(sub)
            if key in self._by_id:
                name = self._by_id[key]
            else:
                mesh = self._decimate(sub)
                if not self._meshable(mesh):
                    continue
                name = "{}_{}".format(base or "mesh", len(self.entries))
                image, uv = (_texture(mesh) if mesh is sub
                             else (None, None))
                if image is None:
                    fname = name + ".stl"
                    with open(os.path.join(self.mesh_dir, fname), "wb") as f:
                        f.write(export_stl(mesh))  # MuJoCo needs BINARY STL
                else:
                    fname = name + ".obj"
                    with open(os.path.join(self.mesh_dir, fname), "w",
                              encoding="utf-8") as f:
                        f.write(_obj_with_uv(mesh, uv))
                    self.materials[name] = self._material(image, name)
                self._by_id[key] = name
                self.entries.append((name, fname, scale, self._is_shell(mesh)))
                self.meshes[name] = mesh
                if self._is_coplanar(mesh):
                    self.coplanar.add(name)
            out.append((name, scale, color))
        return out

    def _material(self, image, mesh_name):
        """Name of the material showing ``image``, written once as PNG."""
        key = id(image)
        texture = self._texture_by_id.get(key)
        if texture is None:
            texture = "{}_tex".format(mesh_name)
            fname = texture + ".png"
            # Fast compression: the PNG is only read back by MuJoCo.
            image.convert("RGB").save(os.path.join(self.mesh_dir, fname),
                                      "PNG", compress_level=1)
            self._texture_by_id[key] = texture
            self.texture_entries.append((texture, fname))
            self.material_entries.append((texture, texture))
        return texture

    def add_convex_parts(self, mesh_geometry):
        """CoACD-decompose a collision mesh into convex parts and return one
        ``(asset_name, scale, None)`` entry per part.

        The file's sub-meshes are decomposed as one: a CAD export splits a
        part by material or surface patch, and decomposing each patch on its
        own yields hundreds of slivers (a single Jedy finger is five
        sub-meshes) without separating what matters, such as a finger's
        hinge from its pad. The parts are cached on disk
        (:func:`convex_decomposition_cached`), so a model converted before
        -- on another machine, even -- needs no ``coacd`` at all. If CoACD is
        unavailable or fails the plain convex hull is used, with a warning."""
        import trimesh
        from trimesh.exchange.stl import export_stl

        from skrobot.utils.convex_decomposition import convex_decomposition_cached

        submeshes = [m for m in (getattr(mesh_geometry, "meshes", None) or [])
                     if isinstance(m, trimesh.Trimesh) and self._meshable(m)]
        scale = getattr(mesh_geometry, "scale", None)
        base = os.path.splitext(os.path.basename(
            getattr(mesh_geometry, "filename", "") or "mesh"))[0]
        if not submeshes:
            return []

        out = []
        for sub in [trimesh.util.concatenate(submeshes)]:
            key = ("coacd", tuple(id(m) for m in submeshes))
            if key in self._by_id:
                for name in self._by_id[key]:
                    out.append((name, scale, None))
                continue
            try:
                parts = convex_decomposition_cached(
                    sub, quality=self.coacd_quality)
            except Exception as e:
                logger.warning(
                    'convex decomposition of %s failed (%s); using its '
                    'single convex hull instead', base, e)
                parts = [sub.convex_hull]
            names = []
            for part in parts:
                # these parts are collision geometry by construction, so a
                # coplanar one is unusable rather than merely visual-only
                if not self._meshable(part) or self._is_coplanar(part):
                    continue
                name = "{}_col{}".format(base or "mesh", len(self.entries))
                fname = name + ".stl"
                with open(os.path.join(self.mesh_dir, fname), "wb") as f:
                    f.write(export_stl(part))  # MuJoCo needs BINARY STL
                self.entries.append((name, fname, scale, self._is_shell(part)))
                self.meshes[name] = part
                names.append(name)
            self._by_id[key] = names
            for name in names:
                out.append((name, scale, None))
        return out


def _texture(mesh):
    """``(image, uv)`` of a textured trimesh, or ``(None, None)``."""
    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None)
    image = getattr(getattr(visual, "material", None), "image", None)
    if image is None:
        image = getattr(getattr(visual, "material", None),
                        "baseColorTexture", None)
    if image is None or uv is None or len(uv) != len(mesh.vertices):
        return None, None
    return image, np.asarray(uv, dtype=float)


def _obj_with_uv(mesh, uv):
    """Wavefront OBJ text of ``mesh`` with one texture coordinate per vertex."""
    lines = ["v {}".format(_fmt(v)) for v in mesh.vertices]
    lines += ["vt {}".format(_fmt(t)) for t in uv]
    lines += ["f {0}/{0} {1}/{1} {2}/{2}".format(*(face + 1))
              for face in np.asarray(mesh.faces)]
    return "\n".join(lines) + "\n"


def _add_geom(parent_el, visual_or_collision, assets, *, collision, rgba=None,
              name_prefix=None, name_counter=None):
    """Emit one <geom> for a Visual/Collision; return True if emitted.

    ``name_prefix`` (normally the link name) makes every geom addressable by
    name, following the MuJoCo convention ``<link>_collision<N>`` /
    ``<link>_visual<N>``. Tools commonly select geoms by name (e.g. to enable
    contact only on the feet, or to attach a contact sensor), and such filtering
    silently breaks down on a model whose geoms are all unnamed. Emitting a
    unique name for each geom keeps the model addressable.
    """
    geom = getattr(visual_or_collision, "geometry", None)
    if geom is None:
        return False
    origin = getattr(visual_or_collision, "origin", None)
    if origin is None:
        origin = np.eye(4)
    pos, quat = matrix2translation_quaternion_wxyz(origin)

    base_attrib = {"pos": _fmt(pos), "quat": _fmt(quat)}

    def _named(attrib):
        """Attach a unique ``<link>_collision<N>`` / ``<link>_visual<N>`` name."""
        if name_prefix is None:
            return attrib
        kind = "collision" if collision else "visual"
        index = 0 if name_counter is None else name_counter[kind]
        if name_counter is not None:
            name_counter[kind] += 1
        return dict(attrib, name="{}_{}{}".format(name_prefix, kind, index))

    if collision:
        base_attrib["group"] = "3"
    else:
        # visual-only: no contact, distinct group so viewers can toggle it.
        base_attrib["group"] = "2"
        base_attrib["contype"] = "0"
        base_attrib["conaffinity"] = "0"

    if geom.box is not None:
        a = dict(base_attrib, type="box",
                 size=_fmt(np.asarray(geom.box.size, dtype=float) / 2.0))
        if rgba is not None:
            a["rgba"] = _fmt(rgba)
        ET.SubElement(parent_el, "geom", _named(a))
        return True
    if geom.cylinder is not None:
        a = dict(base_attrib, type="cylinder",
                 size=_fmt([geom.cylinder.radius, geom.cylinder.length / 2.0]))
        if rgba is not None:
            a["rgba"] = _fmt(rgba)
        ET.SubElement(parent_el, "geom", _named(a))
        return True
    if geom.sphere is not None:
        a = dict(base_attrib, type="sphere", size=_fmt([geom.sphere.radius]))
        if rgba is not None:
            a["rgba"] = _fmt(rgba)
        ET.SubElement(parent_el, "geom", _named(a))
        return True
    if geom.mesh is not None:
        if collision and (getattr(assets, "convex_decompose", False)
                          or name_prefix in getattr(assets, "decompose_links",
                                                    ())):
            subs = assets.add_convex_parts(geom.mesh)
        else:
            subs = assets.add(geom.mesh)
        if not subs:
            return False
        emitted = False
        for name, scale, mesh_color in subs:
            if collision and name in getattr(assets, "coplanar", ()):
                # a flat sheet has no convex hull for MuJoCo to collide with;
                # it stays in the model as a visual geom only
                continue
            emitted = True
            a = dict(base_attrib, type="mesh", mesh=name)
            material = (None if collision
                        else getattr(assets, "materials", {}).get(name))
            # URDF <material> colour wins; else the texture, or the
            # sub-mesh's own colour.
            eff = rgba if rgba is not None else (
                None if material is not None else mesh_color)
            if material is not None and rgba is None:
                a["material"] = material
            if eff is not None:
                a["rgba"] = _fmt(eff)
            ET.SubElement(parent_el, "geom", _named(a))
        return emitted
    return False


def _submesh_rgba(mesh):
    """Dominant colour of a trimesh sub-mesh as [r, g, b, a] in 0..1, or None.

    trimesh keeps the colour in a different place per visual kind:
    ``ColorVisuals`` (glb/ply/obj vertex or face colours) has ``main_color``
    on the visual itself, while ``TextureVisuals`` (COLLADA/.dae, textured
    glTF) has it on ``visual.material``. Reading only the former silently
    turned every .dae robot uniform grey -- the AttributeError was swallowed
    and the geom got no ``rgba`` at all.
    """
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None
    mc = getattr(visual, "main_color", None)
    if mc is None:
        mc = getattr(getattr(visual, "material", None), "main_color", None)
    if mc is None:
        return None
    try:
        rgba = [float(c) / 255.0 for c in mc]
    except (TypeError, ValueError):
        return None
    # An MTL's dissolve ("d 0.15", glass): trimesh keeps it aside, unparsed,
    # and reports the colour opaque.
    kwargs = getattr(getattr(visual, "material", None), "kwargs", None)
    dissolve = kwargs.get("d") if isinstance(kwargs, dict) else None
    if dissolve is not None and len(rgba) == 4:
        if isinstance(dissolve, (list, tuple)):
            dissolve = dissolve[0]
        rgba[3] = float(dissolve)
    return rgba


def _visual_rgba(visual):
    material = getattr(visual, "material", None)
    if material is not None and getattr(material, "color", None) is not None:
        return np.asarray(material.color, dtype=float)
    return None


def _backemf_damping(limit):
    """Viscous damping (N*m*s/rad) implied by a joint's own ``<limit>``.

    A geared DC servo's available torque falls linearly from stall torque at
    zero speed to zero at its no-load speed, and those two numbers are exactly
    the URDF's ``effort`` and ``velocity``. Their ratio is the slope, so a joint
    driven at full torque coasts out at precisely the datasheet no-load speed.
    Leaving it out is the classic servo-robot sim2real failure: the simulation
    swings a limb far faster than the real motor ever could.

    Returns None when the URDF does not carry a usable pair.
    """
    if limit is None:
        return None
    effort = getattr(limit, "effort", None)
    velocity = getattr(limit, "velocity", None)
    if not effort or not velocity or velocity <= 0.0:
        return None
    return float(effort) / float(velocity)


# URDF joint types written as one MJCF joint per degree of freedom, all in
# the joint's body, in skrobot's angle-vector order. MuJoCo applies the
# joints of a body in turn, each in the frame the earlier ones left, which
# is how skrobot composes these joints: PlanarJoint's [u, v, theta] and
# FloatingJoint's [x, y, z, rx, ry, rz] (translation, then body-fixed XYZ).
# Unlike a <freejoint>, this works at any depth of the tree.
_MULTI_DOF_JOINT_DOF = {"planar": 3, "floating": 6}


def mjcf_joint_names(name, joint_type):
    """Names of the MJCF joints a URDF joint is written as.

    Parameters
    ----------
    name : str
        URDF joint name.
    joint_type : str
        URDF joint type.

    Returns
    -------
    names : list[str]
        ``[name]`` for a single-DoF joint; for a planar or floating joint
        one name per degree of freedom, ``name__0``, ``name__1``, ..., in
        the order of the skrobot joint's angle-vector entries.
    """
    dof = _MULTI_DOF_JOINT_DOF.get(joint_type)
    if dof is None:
        return [name]
    return ["{}__{}".format(name, k) for k in range(dof)]


def _multi_dof_components(joint):
    """``(mjcf_type, axis)`` of each MJCF joint of a planar / floating joint."""
    if joint.joint_type == "planar":
        # the URDF axis is the plane normal, as skrobot's PlanarJoint takes it
        basis = _plane_basis(joint.axis)
        return [("slide", basis[:, 0]), ("slide", basis[:, 1]),
                ("hinge", basis[:, 2])]
    eye = np.eye(3)
    return ([("slide", eye[k]) for k in range(3)]
            + [("hinge", eye[k]) for k in range(3)])


def _expand_home(home, urdf):
    """``home`` keyed by MJCF joint name.

    A planar / floating joint may be given by its URDF name with a 3 / 6
    sequence (its skrobot angle-vector entries); it is spread over its
    MJCF joints.
    """
    if home is None:
        return None
    types = {j.name: j.joint_type for j in urdf.joints}
    expanded = {}
    for name, value in home.items():
        names = mjcf_joint_names(name, types.get(name))
        if len(names) == 1:
            expanded[name] = value
            continue
        values = np.asarray(value, dtype=float).reshape(-1)
        if values.shape != (len(names),):
            raise ValueError(
                "home['{}'] needs {} values for a {} joint, got {}".format(
                    name, len(names), types[name], values.size))
        expanded.update(zip(names, values))
    return expanded


def _mimic_source(joint, joints):
    """``(name, multiplier, offset)`` of the joint that ``joint`` follows in
    the end, through any chain of mimics; ``(joint.name, 1.0, 0.0)`` for a
    joint that follows none."""
    name, multiplier, offset = joint.name, 1.0, 0.0
    seen = {name}
    mimic = getattr(joint, "mimic", None)
    while mimic is not None and mimic.joint in joints \
            and mimic.joint not in seen:
        name = mimic.joint
        seen.add(name)
        offset += multiplier * mimic.offset
        multiplier *= mimic.multiplier
        mimic = getattr(joints[name], "mimic", None)
    return name, multiplier, offset


def _home_angles(home, urdf):
    """The ``home`` pose completed for every hinge / slide joint.

    A joint that ``home`` does not name takes the value of its range nearest
    to 0, so 0 whenever the range holds it.  Started at 0 outside its range,
    it would be thrown back by the limit and by its servo in the first steps.
    A mimic joint takes the value its equality constraint asks for, and the
    joint it follows a value that keeps both in range where there is one.
    """
    joints = {j.name: j for j in urdf.joints
              if j.joint_type in ("revolute", "continuous", "prismatic")}
    sources = {name: _mimic_source(j, joints) for name, j in joints.items()}
    ranges = {name: _position_range(j) or (-np.inf, np.inf)
              for name, j in joints.items()}
    # what the joints that follow it leave of a joint's range
    shared = dict(ranges)
    for name, (source, multiplier, offset) in sources.items():
        if name == source or multiplier == 0:
            continue
        ends = sorted((end - offset) / multiplier for end in ranges[name])
        shared[source] = (max(shared[source][0], ends[0]),
                          min(shared[source][1], ends[1]))
    angles = dict(home)
    for name, (source, multiplier, offset) in sources.items():
        if name in home:
            continue
        value = home.get(source)
        if value is None:
            lower, upper = shared[source]
            if lower > upper:
                logger.warning(
                    "No position of joint %s keeps it and the joints that "
                    "mimic it in their ranges; the home pose leaves one of "
                    "them outside", source)
                lower, upper = ranges[source]
            value = min(max(0.0, lower), upper)
        # + 0.0: no "-0" in the file
        angles[name] = multiplier * float(value) + offset + 0.0
    return angles


def _is_frame(link, joint_from_parent, urdf, children_map):
    """Whether ``link`` is a pure frame: hung from its parent by a fixed
    joint, with no geometry and no mass of its own, and nothing but frames
    below it -- a tool tip, a sensor mount, a named coordinate system."""
    if joint_from_parent is None or joint_from_parent.joint_type != "fixed":
        return False
    if getattr(link, "visuals", None) or getattr(link, "collisions", None):
        return False
    inertial = getattr(link, "inertial", None)
    if inertial is not None and getattr(inertial, "mass", 0.0):
        return False
    return all(_is_frame(urdf.link_map[j.child], j, urdf, children_map)
               for j in children_map.get(link.name, []))


def _emit_frame_sites(link, transform, urdf, children_map, parent_el):
    """Write the frame ``link``, and the frames below it, as sites on
    ``parent_el``; ``transform`` is its pose in that body's frame."""
    pos, quat = matrix2translation_quaternion_wxyz(transform)
    ET.SubElement(parent_el, "site", {"name": link.name, "pos": _fmt(pos),
                                      "quat": _fmt(quat), "size": "0.005",
                                      "group": "4"})
    for child_joint in children_map.get(link.name, []):
        _emit_frame_sites(urdf.link_map[child_joint.child],
                          transform @ child_joint.origin, urdf, children_map,
                          parent_el)


def _emit_body(link, joint_from_parent, urdf, assets, children_map,
               parent_el, actuated, qpos_layout, add_free_joint=False,
               backemf_damping=False):
    """Recursively emit <body> for `link` under `parent_el`.

    When ``add_free_joint`` is True a ``<freejoint>`` is emitted on this body,
    turning it into a floating base. This is used when the URDF root is a
    virtual ``world`` link whose single child (the real base, e.g. a torso) is
    attached by a fixed joint: with ``floating_base`` the weld must become a
    free joint instead. Recursive children always default to False.

    A pure frame link (see :func:`_is_frame`) becomes a ``<site>`` on
    ``parent_el`` instead: that is how MuJoCo names a point on a body (sensors,
    weld/connect constraints, ``MjSpec.attach`` and ``data.site_xpos`` all take
    a site), and an empty body would also pass for the end of a limb to
    anything that looks for leaf bodies.
    """
    if not add_free_joint and _is_frame(link, joint_from_parent, urdf,
                                        children_map):
        _emit_frame_sites(link, joint_from_parent.origin, urdf, children_map,
                          parent_el)
        return
    body_attrib = {"name": link.name}
    if joint_from_parent is not None:
        pos, quat = matrix2translation_quaternion_wxyz(joint_from_parent.origin)
        body_attrib["pos"] = _fmt(pos)
        body_attrib["quat"] = _fmt(quat)
    body = ET.SubElement(parent_el, "body", body_attrib)

    if add_free_joint:
        ET.SubElement(body, "freejoint", {"name": "floating_base"})

    # joint (movable only; fixed joint -> no <joint> element = weld)
    if joint_from_parent is not None \
            and joint_from_parent.joint_type in _MULTI_DOF_JOINT_DOF:
        # One unlimited, unactuated MJCF joint per degree of freedom: a
        # URDF <limit> does not say which entry it bounds, and robot
        # interfaces do not command these joints.
        names = mjcf_joint_names(joint_from_parent.name,
                                 joint_from_parent.joint_type)
        for name, (kind, axis) in zip(
                names, _multi_dof_components(joint_from_parent)):
            ET.SubElement(body, "joint", {
                "name": name, "type": kind, "pos": "0 0 0",
                "axis": _fmt(axis)})
            qpos_layout.append(name)
    elif joint_from_parent is not None \
            and joint_from_parent.joint_type != "fixed":
        jt = joint_from_parent.joint_type
        if jt not in ("revolute", "continuous", "prismatic"):
            # Not one hinge about its axis; writing it as one would give a
            # model with other degrees of freedom and no sign of it.
            raise ValueError(
                "URDF joint '{}' is of type '{}', which the MJCF converter "
                "does not support".format(joint_from_parent.name, jt))
        j = {"name": joint_from_parent.name, "pos": "0 0 0",
             "axis": _fmt(joint_from_parent.axis)}
        if jt == "prismatic":
            j["type"] = "slide"
        else:
            j["type"] = "hinge"
        limit = getattr(joint_from_parent, "limit", None)
        position_range = _position_range(joint_from_parent)
        if position_range is not None:
            j["range"] = _fmt(position_range)
            if limit.lower == limit.upper:
                logger.warning(
                    "Joint %s has a zero-width range (lower == upper == %g); "
                    "it is kept at that position with range %s",
                    joint_from_parent.name, limit.lower, j["range"])
        if backemf_damping:
            damping = _backemf_damping(limit)
            if damping is not None:
                j["damping"] = "{:.9g}".format(damping)
        ET.SubElement(body, "joint", j)
        # every movable joint (mimic included) contributes one qpos entry, in
        # this creation order -- used to lay out the optional home keyframe.
        qpos_layout.append(joint_from_parent.name)
        if joint_from_parent.mimic is None:
            actuated.append(joint_from_parent)

    _emit_link_content(link, body, assets)

    # recurse
    for child_joint in children_map.get(link.name, []):
        child_link = urdf.link_map[child_joint.child]
        _emit_body(child_link, child_joint, urdf, assets, children_map,
                   body, actuated, qpos_layout,
                   backemf_damping=backemf_damping)


def _axis_rotation(axis, angle):
    """Rotation of ``angle`` radians about ``axis`` (Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        return np.eye(3)
    axis = axis / norm
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    return (np.eye(3) + np.sin(angle) * skew
            + (1.0 - np.cos(angle)) * (skew @ skew))


def _attr_floats(el, name, default):
    return np.asarray([float(v) for v in (el.get(name) or default).split()],
                      dtype=float)


def _collision_extreme_z(body_el, rot, pos, assets, scales):
    """Lowest world z reached by ``body_el``'s own collision geoms, or None."""
    lowest = None
    for geom in body_el.findall("geom"):
        if geom.get("group") != "3":                    # 3 = collision
            continue
        geom_rot = quaternion2matrix(_attr_floats(geom, "quat", "1 0 0 0"))
        geom_pos = _attr_floats(geom, "pos", "0 0 0")
        size = _attr_floats(geom, "size", "0")
        gtype = geom.get("type")
        if gtype == "mesh":
            mesh = assets.meshes.get(geom.get("mesh"))
            if mesh is None:
                continue
            local = np.asarray(mesh.vertices, dtype=float)
            scale = scales.get(geom.get("mesh"))
            if scale is not None:
                local = local * np.asarray(scale, dtype=float)
        elif gtype == "box":
            local = np.array([[sx * size[0], sy * size[1], sz * size[2]]
                              for sx in (-1, 1) for sy in (-1, 1)
                              for sz in (-1, 1)], dtype=float)
        elif gtype == "sphere":
            # a sphere's lowest point is its centre minus the radius along
            # world -z whatever the rotation, so subtract after transforming
            centre = rot @ geom_pos + pos
            z = float(centre[2] - size[0])
            lowest = z if lowest is None else min(lowest, z)
            continue
        elif gtype == "cylinder":
            local = np.array([[sx * size[0], sy * size[0], sz * size[1]]
                              for sx in (-1, 1) for sy in (-1, 1)
                              for sz in (-1, 1)], dtype=float)
        else:
            continue
        if len(local) == 0:
            continue
        world = (rot @ (geom_rot @ local.T + geom_pos[:, None])).T + pos
        z = float(world[:, 2].min())
        lowest = z if lowest is None else min(lowest, z)
    return lowest


def _ground_clearance(worldbody, assets, home):
    """How far to lift the model so nothing is below ``z = 0`` in ``home``.

    Walks the emitted body tree with the base at the pose its ``<body>`` has
    (the origin, or that of the joint to ``world``), so what is measured
    is the geometry that actually reached the MJCF -- not the URDF's, which may
    carry sub-meshes MuJoCo could not compile.  Measured over every collision
    geom rather than a guessed set of feet, so a low-slung belly does not spawn
    inside the floor either.
    """
    scales = {name: scale for name, _fname, scale, _shell in assets.entries}
    lowest = [None]

    def walk(parent_el, parent_rot, parent_pos):
        for body in parent_el.findall("body"):
            rot = parent_rot @ quaternion2matrix(
                _attr_floats(body, "quat", "1 0 0 0"))
            pos = parent_pos + parent_rot @ _attr_floats(body, "pos", "0 0 0")
            # every joint of the body, in turn (a planar / floating
            # joint is several)
            for joint in body.findall("joint"):
                angle = float(home.get(joint.get("name"), 0.0))
                axis = _attr_floats(joint, "axis", "0 0 1")
                if joint.get("type") == "slide":
                    pos = pos + rot @ (axis * angle)
                else:
                    rot = rot @ _axis_rotation(axis, angle)
            z = _collision_extreme_z(body, rot, pos, assets, scales)
            if z is not None and (lowest[0] is None or z < lowest[0]):
                lowest[0] = z
            walk(body, rot, pos)

    walk(worldbody, np.eye(3), np.zeros(3))
    return 0.0 if lowest[0] is None else -lowest[0]


def _free_base_qpos(worldbody, base_height, clearance):
    """The free joint's part of the home keyframe.

    A free joint's qpos is the pose of its body in the world, not an offset
    from the ``pos`` / ``quat`` the ``<body>`` carries, so those have to be in
    it: a base hung from a ``world`` link by a joint with an origin would
    otherwise start somewhere else than the model puts it.

    Parameters
    ----------
    worldbody : xml.etree.ElementTree.Element
        ``<worldbody>`` holding the body with the ``<freejoint>``.
    base_height : float or None
        Height (m) the base is to have, or None to lift it by ``clearance``.
    clearance : float
        Lift (m) that puts the model on the floor.

    Returns
    -------
    qpos : list of float
        ``[x, y, z, qw, qx, qy, qz]``.
    """
    body = next(b for b in worldbody.findall("body")
                if b.find("freejoint") is not None)
    x, y, z = _attr_floats(body, "pos", "0 0 0")
    z = z + clearance if base_height is None else base_height
    return [x, y, z] + list(_attr_floats(body, "quat", "1 0 0 0"))


def urdf_to_mjcf(urdf, out_path, mesh_dir=None, floating_base=False,
                 add_position_actuators=True, actuator_kp=50.0,
                 actuator_type="position", actuator_kv=None,
                 joint_armature=0.0, joint_damping=0.0,
                 add_ground=True, gravity=(0, 0, -9.81), integrator=None,
                 self_collision=False, add_actuator_forcerange=True,
                 self_collision_margin=0.001,
                 home=None, home_base_height=0.0,
                 convex_decompose_collision=False, coacd_quality='balanced',
                 convex_decompose_links=()):
    """Convert a URDF to an MJCF file.

    A link with no geometry and no mass, fixed to its parent with only such
    links below it, is a frame (a tool tip, a sensor mount) and is written as a
    ``<site>`` of the same name on the nearest real body, not as an empty body.

    Parameters
    ----------
    urdf : str or skrobot.utils.urdf.URDF
        Path to a ``.urdf`` file, or an already-parsed URDF object.
    out_path : str
        Where to write the ``.xml`` MJCF. Mesh assets go in ``mesh_dir``
        (default ``<out_dir>/assets``), referenced relatively via ``meshdir``.
    floating_base : bool
        If True the base link gets a free joint; otherwise it is welded to world.
    add_position_actuators : bool
        Emit one ``<position>`` actuator per actuated joint.
    actuator_kp : float
        Proportional gain for the position actuators.
    actuator_type : str
        ``'position'`` (default), ``'velocity'`` or ``'motor'``: which
        actuator element is emitted per joint.
    actuator_kv : float or None
        Velocity gain. For ``'velocity'`` actuators it is the tracking gain
        (``None`` means 1.0). For ``'position'`` actuators it is the
        D term of the servo's PD loop, written as the ``kv`` attribute
        (MuJoCo >= 3.1.0); ``None`` or 0 writes no ``kv`` (pure P control).
        MuJoCo integrates actuator ``kv`` implicitly only with the
        ``implicit``/``implicitfast`` integrators, not with Euler -- pass
        ``integrator='implicitfast'`` together with it on stiff, light
        joints (https://mujoco.readthedocs.io/en/stable/XMLreference.html).
    joint_armature : float
        Rotor inertia (``armature``) put on every joint through
        ``<default><joint>``; 0 writes none.
    integrator : str or None
        MuJoCo integrator written on ``<option>`` (``'Euler'``,
        ``'RK4'``, ``'implicit'``, ``'implicitfast'``). ``None`` leaves
        MuJoCo's default (Euler).
    add_ground : bool
        Add a ground plane + light for a usable scene.
    self_collision : bool or 'auto'
        If False (default) the robot's collision geoms are put on a
        ``contype=2 conaffinity=1`` mask while the ground stays ``1/1``, so the
        robot collides with the ground but *not with itself*. Legged-locomotion
        training almost always wants this off unless an explicit adjacency
        filter is provided -- self intersections of neighbouring links cause
        spawn-time blow-ups. Set True to keep full self-collision.
        ``'auto'`` is that adjacency filter: full self-collision, except
        between pairs of bodies whose collision geoms already touch (are
        closer than ``self_collision_margin``) in the zero pose or the
        ``home`` pose -- neighbouring modules, a link and the bracket it is
        bolted to. Those pairs get a ``<contact><exclude>``; every other
        pair (two fingers of a hand, a finger and the palm it curls onto,
        two legs) collides. Needs the ``mujoco`` package.
    self_collision_margin : float
        Distance [m] under which two bodies count as touching for
        ``self_collision='auto'``.
    add_actuator_forcerange : bool
        If True (default) position/velocity actuators get a ``forcerange`` taken
        from the URDF joint effort limit, so RL policies cannot command
        physically impossible torques (a classic "the humanoid flies" exploit).
    joint_damping : float or 'backemf'
        Viscous damping on every joint. A number goes on ``<default><joint>``,
        the same value everywhere. ``'backemf'`` instead gives each joint its
        own ``effort / velocity`` -- the torque-speed slope of that joint's
        actual servo -- which is what a robot built from more than one motor
        type needs (see :func:`_backemf_damping`).
    home : dict[str, float] or None
        Optional joint-name -> angle (rad) map. When given, a ``<keyframe>``
        named ``home`` is emitted so callers can reset to a known stable pose.
        A joint absent from the map takes the value of its range nearest to 0
        (0 when the range holds it, or without a range), and a mimic joint the
        value that follows from the joint it mimics.
    home_base_height : float or 'auto'
        Base-link height (m) used for the free-joint part of the home keyframe
        when ``floating_base`` is True; the rest of the base's pose there is
        the one its ``<body>`` has. ``'auto'`` measures the height instead: the
        height at which no collision geom sits below the floor in the home pose,
        so the model rests on the ground rather than starting inside it or
        dropping into it.
    convex_decompose_collision : bool
        If True, run CoACD on every *collision* mesh and emit its convex parts
        as separate geoms, instead of letting MuJoCo collapse the mesh to a
        single coarse convex hull. Off by default because CoACD is slow
        (seconds to tens of seconds per mesh). Needs the optional ``coacd``
        package unless the result is cached (see
        :func:`skrobot.utils.convex_decomposition.convex_decomposition_cached`);
        falls back to the plain convex hull per mesh, with a warning, if it
        fails.
    coacd_quality : str
        CoACD preset for the decomposition: ``'balanced'`` (default, faster)
        or ``'fine'`` (tighter fit).
    convex_decompose_links : iterable of str
        Links whose collision meshes are decomposed even when
        ``convex_decompose_collision`` is False -- typically the fingers, where
        a single convex hull fills the space the gripper closes on.

    Returns
    -------
    str
        The MJCF XML written to ``out_path``.
    """
    from skrobot.utils.urdf import URDF
    from skrobot.utils.urdf_mesh import enable_mesh_cache

    if isinstance(urdf, str):
        # One file referenced by many links (a room's 48 desks) loads once,
        # so it is also written once.
        with enable_mesh_cache():
            urdf = URDF.load(urdf)

    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    if mesh_dir is None:
        mesh_dir = os.path.join(out_dir, "assets")
    assets = _MeshAssets(mesh_dir)
    assets.convex_decompose = convex_decompose_collision
    assets.decompose_links = frozenset(convex_decompose_links)
    assets.coacd_quality = coacd_quality

    # children map: parent link name -> [joints]
    children_map = {}
    for joint in urdf.joints:
        children_map.setdefault(joint.parent, []).append(joint)

    root = ET.Element("mujoco", {"model": urdf.name or "robot"})
    ET.SubElement(root, "compiler", {
        "angle": "radian", "autolimits": "true",
        "meshdir": os.path.relpath(mesh_dir, out_dir),
        "texturedir": os.path.relpath(mesh_dir, out_dir)})
    option = {"gravity": _fmt(gravity)}
    if integrator is not None:
        option["integrator"] = integrator
    ET.SubElement(root, "option", option)

    # 'backemf' damping is per joint, so it is written on each <joint> as the
    # tree is emitted rather than once on <default>.
    backemf = joint_damping == "backemf"
    global_damping = 0.0 if backemf else joint_damping

    # A little rotor inertia (armature) and damping on every joint models real
    # geared servos and keeps velocity/position actuators numerically stable --
    # bare URDF inertias are often too small for a stiff servo at these timesteps.
    if joint_armature or global_damping or not self_collision:
        default = ET.SubElement(root, "default")
        if joint_armature or global_damping:
            jd = {}
            if joint_armature:
                jd["armature"] = "{:.9g}".format(joint_armature)
            if global_damping:
                jd["damping"] = "{:.9g}".format(global_damping)
            ET.SubElement(default, "joint", jd)
        if not self_collision:
            # Default mask for every geom: contype=2 conaffinity=1. Collision
            # geoms inherit it; the ground overrides to 1/1 below and visual
            # geoms override to 0/0. Two robot geoms (2/1 vs 2/1) then never
            # collide, while robot(2/1)-vs-ground(1/1) does.
            ET.SubElement(default, "geom",
                          {"contype": "2", "conaffinity": "1"})

    asset_el = ET.SubElement(root, "asset")
    worldbody = ET.SubElement(root, "worldbody")
    if add_ground:
        ET.SubElement(worldbody, "light", {"pos": "0 0 3", "dir": "0 0 -1",
                                           "directional": "true"})
        ET.SubElement(worldbody, "geom", {"name": "ground", "type": "plane",
                                          "size": "5 5 0.1",
                                          "contype": "1", "conaffinity": "1",
                                          "rgba": "0.8 0.8 0.8 1"})

    base_link = urdf.base_link
    has_free_joint = False
    free_world_children = False
    if base_link.name == "world":
        # URDF virtual root: MuJoCo already has a built-in "world" body, so don't
        # create another (would collide); attach the base link's children to it.
        base_body = worldbody
        if floating_base:
            world_children = children_map.get(base_link.name, [])
            if len(world_children) == 1:
                # The single real base (torso) is welded to `world` by a fixed
                # joint; with floating_base that weld must become a free joint.
                free_world_children = True
                has_free_joint = True
            else:
                import warnings
                warnings.warn(
                    "floating_base requested but URDF root 'world' has "
                    "{} children; leaving the base welded (a single floating "
                    "base is ambiguous).".format(len(world_children)))
    else:
        base_body = ET.SubElement(worldbody, "body",
                                  {"name": base_link.name, "pos": "0 0 0"})
        if floating_base:
            ET.SubElement(base_body, "freejoint", {"name": "floating_base"})
            has_free_joint = True
        _emit_link_content(base_link, base_body, assets)
    actuated = []
    qpos_layout = []  # ordered movable-joint names, for the home keyframe
    for child_joint in children_map.get(base_link.name, []):
        child_link = urdf.link_map[child_joint.child]
        _emit_body(child_link, child_joint, urdf, assets, children_map,
                   base_body, actuated, qpos_layout,
                   add_free_joint=free_world_children,
                   backemf_damping=backemf)

    # mesh assets -- only the ones a geom actually ended up referencing, since
    # a coplanar sub-mesh used solely as collision geometry is dropped above
    referenced = {g.get("mesh") for g in root.iter("geom")}
    for name, fname, scale, shell in assets.entries:
        if name not in referenced:
            continue
        attrs = {"name": name, "file": fname}
        if scale is not None:
            attrs["scale"] = _fmt(scale)
        if shell:
            # a flat/open mesh encloses no volume, so MuJoCo cannot derive a
            # solid inertia from it and refuses to compile the model; shell
            # inertia spreads the mass over the surface instead
            attrs["inertia"] = "shell"
        ET.SubElement(asset_el, "mesh", attrs)
    used = {g.get("material") for g in root.iter("geom")}
    for texture, fname in assets.texture_entries:
        if texture in used:
            ET.SubElement(asset_el, "texture", {
                "name": texture, "type": "2d", "file": fname})
    for material, texture in assets.material_entries:
        if material in used:
            ET.SubElement(asset_el, "material", {
                "name": material, "texture": texture})

    # mimic joints -> equality constraints
    mimic_joints = [j for j in urdf.joints
                    if getattr(j, "mimic", None) is not None]
    if mimic_joints:
        eq = ET.SubElement(root, "equality")
        for j in mimic_joints:
            m = j.mimic
            ET.SubElement(eq, "joint", {
                "joint1": j.name, "joint2": m.joint,
                "polycoef": _fmt([m.offset, m.multiplier, 0, 0, 0])})

    # actuators
    # One actuator per actuated joint. actuator_type selects the operating mode:
    #   position -> <position kp>  (joint tracks a target angle)
    #   velocity -> <velocity kv>  (joint tracks a target rate)
    #   motor    -> <motor>        (direct torque/force command)
    if add_position_actuators and actuated:
        act = ET.SubElement(root, "actuator")
        for j in actuated:
            limit = getattr(j, "limit", None)
            position_range = _position_range(j)
            a = {"name": j.name + "_act", "joint": j.name}
            effort = getattr(limit, "effort", None) if limit is not None else None
            if actuator_type == "velocity":
                kv = 1.0 if actuator_kv is None else actuator_kv
                a["kv"] = "{:.9g}".format(kv)
                if limit is not None and getattr(limit, "velocity", None):
                    a["ctrlrange"] = _fmt([-limit.velocity, limit.velocity])
                if add_actuator_forcerange and effort:
                    a["forcerange"] = _fmt([-effort, effort])
                ET.SubElement(act, "velocity", a)
            elif actuator_type == "motor":
                if effort:
                    a["ctrlrange"] = _fmt([-effort, effort])
                ET.SubElement(act, "motor", a)
            else:  # position
                a["kp"] = "{:.9g}".format(actuator_kp)
                if actuator_kv:
                    a["kv"] = "{:.9g}".format(actuator_kv)
                if position_range is not None:
                    a["ctrlrange"] = _fmt(position_range)
                # Cap the torque a position servo can apply to the real motor's
                # effort limit, so an RL policy cannot exploit unbounded torque
                # (the classic "small humanoid learns to fly" failure).
                if add_actuator_forcerange and effort:
                    a["forcerange"] = _fmt([-effort, effort])
                ET.SubElement(act, "position", a)

    # home keyframe: qpos = [free-joint (7)] + one entry per movable joint,
    # in creation order (qpos_layout).
    home = _expand_home(home, urdf)
    if home is not None:
        home = _home_angles(home, urdf)
        qpos = []
        if has_free_joint:
            if home_base_height == "auto":
                qpos += _free_base_qpos(
                    worldbody, None, _ground_clearance(worldbody, assets, home))
            else:
                qpos += _free_base_qpos(
                    worldbody, float(home_base_height), 0.0)
        for jname in qpos_layout:
            qpos.append(float(home.get(jname, 0.0)))
        key_el = ET.SubElement(root, "keyframe")
        ET.SubElement(key_el, "key", {"name": "home", "qpos": _fmt(qpos)})

    _indent(root)
    tree = ET.ElementTree(root)
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    if self_collision == "auto":
        pairs = _touching_body_pairs(out_path, self_collision_margin)
        if pairs:
            contact_el = ET.SubElement(root, "contact")
            for body1, body2 in pairs:
                ET.SubElement(contact_el, "exclude",
                              {"body1": body1, "body2": body2})
            _indent(root)
            tree = ET.ElementTree(root)
            tree.write(out_path, encoding="utf-8", xml_declaration=False)
    return ET.tostring(root, encoding="unicode")


def _touching_body_pairs(xml_path, margin):
    """Body pairs whose collision geoms touch in the zero / home pose.

    Parameters
    ----------
    xml_path : str
        A compiled-ready MJCF (meshes resolvable from it).
    margin : float
        Geoms closer than this [m] count as touching.

    Returns
    -------
    list of tuple of str
        Sorted ``(body1, body2)`` name pairs. Parent-child pairs are
        included: MuJoCo's parent filter does not apply when the parent is
        welded to the world (every link of a fixed-base robot up to the
        first joint), so it cannot be relied on. Pairs within one weld
        group (never collided by MuJoCo) are left out.
    """
    import itertools

    import mujoco

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    poses = [model.qpos0.copy()]
    for k in range(model.nkey):
        poses.append(model.key_qpos[k].copy())
    geoms = [g for g in range(model.ngeom)
             if (model.geom_contype[g] or model.geom_conaffinity[g])
             and model.geom_bodyid[g] != 0]
    pairs = set()
    for qpos in poses:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        for g1, g2 in itertools.combinations(geoms, 2):
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            # bodies welded together never collide in MuJoCo
            if model.body_weldid[b1] == model.body_weldid[b2]:
                continue
            key = tuple(sorted((model.body(b1).name, model.body(b2).name)))
            if key in pairs:
                continue
            distance = mujoco.mj_geomDistance(model, data, g1, g2, margin, None)
            if distance < margin:
                pairs.add(key)
    return sorted(pairs)


def _inertial_attrib(inertial, link_name=None):
    """Return MJCF <inertial> attributes as pos + mass + diaginertia + quat,
    regularizing the tensor so MuJoCo accepts it (positive eigenvalues and the
    triangle inequality, both of which raw URDF inertias frequently violate).

    A negative principal moment or a violated triangle inequality means the
    URDF itself is wrong (often a mistyped off-diagonal term), so the
    correction is logged as a warning naming the link; raising a tiny positive
    moment to the 1e-9 floor is not."""
    origin = np.asarray(getattr(inertial, "origin", np.eye(4)), dtype=float)
    pos = origin[:3, 3]
    rot = origin[:3, :3]
    inertia = rot @ np.asarray(inertial.inertia, dtype=float) @ rot.T
    inertia = 0.5 * (inertia + inertia.T)               # symmetrize
    moments, axes = np.linalg.eigh(inertia)             # ascending, orthonormal cols
    if np.linalg.det(axes) < 0:                         # make it a proper rotation
        axes[:, 0] = -axes[:, 0]
    raw_moments = moments.copy()
    moments = np.clip(moments, 1e-9, None)              # positive-definite
    lo, mid, hi = moments                               # ascending
    if hi > lo + mid:                                   # triangle inequality
        hi = lo + mid
    moments = np.array([lo, mid, hi])
    scale = max(float(np.abs(raw_moments).max()), 1e-12)
    negative = raw_moments[0] < -1e-6 * scale
    triangle = raw_moments[2] > (raw_moments[0] + raw_moments[1]) + 1e-6 * scale
    if negative or triangle:
        reasons = []
        if negative:
            reasons.append('not positive definite')
        if triangle:
            reasons.append('violates the triangle inequality')
        logger.warning(
            'link %s: URDF inertia %s; principal moments %s replaced by %s '
            '(check the <inertia> values)',
            link_name, ' and '.join(reasons), _fmt(raw_moments),
            _fmt(moments))
    from skrobot.coordinates.math import matrix2quaternion
    quat = matrix2quaternion(axes)                      # principal-axes frame [wxyz]
    return {
        "pos": _fmt(pos),
        "mass": "{:.9g}".format(float(inertial.mass)),
        "diaginertia": _fmt(moments),
        "quat": _fmt(quat),
    }


def apply_mimic_qpos(model, qpos):
    """Set every mimic joint in ``qpos`` from the joint it follows.

    :func:`urdf_to_mjcf` writes a URDF ``mimic`` as a joint equality, which
    MuJoCo satisfies only through the constraint solver while stepping.
    ``mj_forward`` on a hand-written qpos (forward kinematics, rendering a
    pose) leaves the mimic joint at its previous value, so a gripper finger
    driven by a mimic stays where it was. Call this after writing the
    actuated joints and before ``mj_forward``.

    Every active one-to-one joint equality is applied, using MuJoCo's
    definition ``y - y0 = a0 + a1 d + a2 d^2 + a3 d^3 + a4 d^4`` with
    ``d = x - x0``, where ``x``/``y`` are the followed/mimic joint positions
    and ``x0``/``y0`` their ``qpos0``.

    Parameters
    ----------
    model : mujoco.MjModel
        Model whose ``<equality><joint>`` elements define the couplings.
    qpos : numpy.ndarray
        Joint positions of length ``model.nq``, modified in place.

    Returns
    -------
    numpy.ndarray
        ``qpos``.

    Raises
    ------
    ValueError
        If a mimic joint follows another mimic joint (a chain), whose result
        would depend on the order the equalities are listed in.

    Examples
    --------
    >>> data.qpos[model.jnt_qposadr[gripper_id]] = 0.5  # doctest: +SKIP
    >>> apply_mimic_qpos(model, data.qpos)              # doctest: +SKIP
    >>> mujoco.mj_forward(model, data)                  # doctest: +SKIP
    """
    import mujoco

    couplings = []
    for e in range(model.neq):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        if not model.eq_active0[e] or model.eq_obj2id[e] < 0:
            continue  # inactive, or a joint locked to a constant
        follower = model.jnt_qposadr[model.eq_obj1id[e]]
        leader = model.jnt_qposadr[model.eq_obj2id[e]]
        couplings.append((follower, leader, model.eq_data[e][:5]))
    followers = {f for f, _, _ in couplings}
    for follower, leader, _ in couplings:
        if leader in followers:
            raise ValueError(
                'mimic chains are not supported: the joint at qpos[{}] '
                'follows another mimic joint'.format(follower))
    for follower, leader, coef in couplings:
        d = qpos[leader] - model.qpos0[leader]
        qpos[follower] = model.qpos0[follower] + (
            coef[0] + coef[1] * d + coef[2] * d ** 2 + coef[3] * d ** 3
            + coef[4] * d ** 4)
    return qpos


def _emit_link_content(link, body_el, assets):
    inertial = getattr(link, "inertial", None)
    if inertial is not None and getattr(inertial, "mass", 0.0):
        try:
            ET.SubElement(body_el, "inertial",
                          _inertial_attrib(inertial,
                                           getattr(link, "name", None)))
        except Exception:
            pass  # degenerate inertial -> let MuJoCo infer from geoms
    # One counter per link so names are unique and stable across sub-meshes.
    counter = {"visual": 0, "collision": 0}
    link_name = getattr(link, "name", None)
    for vis in getattr(link, "visuals", []) or []:
        _add_geom(body_el, vis, assets, collision=False, rgba=_visual_rgba(vis),
                  name_prefix=link_name, name_counter=counter)
    for col in getattr(link, "collisions", []) or []:
        _add_geom(body_el, col, assets, collision=True,
                  name_prefix=link_name, name_counter=counter)


def _indent(elem, level=0):
    pad = "\n" + "  " * level
    if len(elem):
        if not (elem.text or "").strip():
            elem.text = pad + "  "
        for child in elem:
            _indent(child, level + 1)
        if not (elem.tail or "").strip():
            elem.tail = pad
        if not (child.tail or "").strip():
            child.tail = pad
    elif level and not (elem.tail or "").strip():
        elem.tail = pad

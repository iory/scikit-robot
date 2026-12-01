"""
Spawn heights that keep a robot's collision geometry off the ground.

A robot spawned at ``z = 0`` in a simulator with a ground plane usually
starts with some collision geometry below it.  A physics engine then
pushes the two apart, which for a robot fixed to the world can drive the
joints far out of range.  These helpers compute, from a URDF's collision
geometry, how high to spawn the root link instead.

Each takes the URDF as a file path or as its XML text.  Meshes are read
by ``mesh_loader`` when one is given -- for a description whose meshes
are not on disk yet, such as a package still being assembled in memory --
and otherwise resolved against the URDF's directory (the current
directory for XML text) like :func:`skrobot.utils.urdf.load_meshes` does.
"""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# Joint types whose child can move arbitrarily far from the parent.
_UNBOUNDED_JOINT_TYPES = ("floating", "planar")


def _default_mesh_loader(base_path):
    """``filename -> (N, 3) vertices in metres`` resolving against ``base_path``."""
    from skrobot.utils.urdf import get_filename
    from skrobot.utils.urdf import load_meshes

    def load(filename):
        path = get_filename(str(base_path), filename)
        if path is None:
            return None
        meshes = load_meshes(path)
        if not meshes:
            return None
        return np.vstack([np.asarray(m.vertices) for m in meshes])

    return load


def _parse(urdf, mesh_loader):
    """``(<robot> element, mesh loader)`` for a URDF path or XML text."""
    text = urdf if isinstance(urdf, str) and urdf.lstrip().startswith("<") else None
    if text is not None:
        root = ET.fromstring(text)
        base_path = Path.cwd()
    else:
        root = ET.parse(str(urdf)).getroot()
        base_path = Path(urdf).parent
    if mesh_loader is None:
        mesh_loader = _default_mesh_loader(base_path)
    return root, mesh_loader


def _collision_points(collision, mesh_loader):
    """Points spanning one ``<collision>`` geometry in its own frame, or None."""
    geometry = collision.find("geometry")
    if geometry is None:
        return None
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    box = geometry.find("box")
    if box is not None:
        return corners * np.array([float(v) for v in box.get("size").split()]) / 2.0
    sphere = geometry.find("sphere")
    if sphere is not None:
        return corners * float(sphere.get("radius"))
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        r = float(cylinder.get("radius"))
        return corners * np.array([r, r, float(cylinder.get("length")) / 2.0])
    mesh = geometry.find("mesh")
    if mesh is None or mesh.get("filename") is None:
        return None
    vertices = mesh_loader(mesh.get("filename"))
    if vertices is None or len(vertices) == 0:
        return None
    scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
    return np.asarray(vertices, dtype=float).reshape(-1, 3) * scale


def _link_collision_points(link, mesh_loader):
    """Every collision point of ``link`` in the link frame, or None."""
    from skrobot.utils.urdf import parse_origin

    chunks = []
    for collision in link.findall("collision"):
        points = _collision_points(collision, mesh_loader)
        if points is None:
            continue
        mat = parse_origin(collision)
        chunks.append(points @ mat[:3, :3].T + mat[:3, 3])
    if not chunks:
        return None
    return np.vstack(chunks)


def lowest_collision_height(urdf, mesh_loader=None):
    """Lowest z of any collision geometry at the zero pose, or None if unknown.

    Every joint is taken at zero, which is the pose the generated Gazebo
    launch starts in (``initial_positions.yaml``).

    Parameters
    ----------
    urdf : str or Path
        URDF file, or its XML text.
    mesh_loader : callable, optional
        ``mesh_loader(filename)`` gets a ``<mesh filename>`` as written in
        the URDF and returns its vertices, ``(N, 3)``, or None if it
        cannot be read.  The URDF's ``<mesh scale>`` is applied to them
        afterwards, so return what :func:`skrobot.utils.urdf.load_meshes`
        would: a unit the file declares already converted to metres.

    Returns
    -------
    float or None
        Height in metres, in the frame of the URDF's root link.
    """
    from skrobot.assembly.module_assembly import RobotAssembly

    root, mesh_loader = _parse(urdf, mesh_loader)
    link_to_world = RobotAssembly._link_transforms(root)
    lowest = None
    for link in root.findall("link"):
        points = _link_collision_points(link, mesh_loader)
        if points is None:
            continue
        mat = link_to_world[link.get("name")]
        z = float((points @ mat[:3, :3].T + mat[:3, 3])[:, 2].min())
        lowest = z if lowest is None else min(lowest, z)
    return lowest


def collision_reach(urdf, mesh_loader=None):
    """Upper bound on how far any collision point gets from the root link's origin.

    The bound holds for every joint value.  Links joined by ``fixed``
    joints are taken as one rigid body, so where a fixed link's frame sits
    does not change the result.  Along each chain of moving joints it adds
    the distance from one moving joint to the next, the largest travel of
    every prismatic joint, and the farthest collision point of the body
    from its moving joint, so it does not depend on how revolute joints are
    turned.

    Parameters
    ----------
    urdf : str or Path
        URDF file, or its XML text.
    mesh_loader : callable, optional
        ``mesh_loader(filename)`` gets a ``<mesh filename>`` as written in
        the URDF and returns its vertices, ``(N, 3)``, or None if it
        cannot be read.  The URDF's ``<mesh scale>`` is applied to them
        afterwards, so return what :func:`skrobot.utils.urdf.load_meshes`
        would: a unit the file declares already converted to metres.

    Returns
    -------
    float or None
        Distance in metres, or None if no collision geometry was readable.

    Raises
    ------
    ValueError
        If a ``floating`` or ``planar`` joint, or a prismatic joint without
        limits, lets a link move arbitrarily far.
    """
    from skrobot.utils.urdf import parse_origin

    root, mesh_loader = _parse(urdf, mesh_loader)
    parent_joint = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            parent_joint[child.get("link")] = joint

    # body[link] = (moving-joint frame the link rides on, link -> body transform)
    bodies = {}

    def body(link_name):
        if link_name in bodies:
            return bodies[link_name]
        joint = parent_joint.get(link_name)
        if joint is None or joint.get("type") != "fixed":
            result = (link_name, np.eye(4))
        else:
            parent_body, parent_T = body(joint.find("parent").get("link"))
            result = (parent_body, parent_T @ parse_origin(joint))
        bodies[link_name] = result
        return result

    # offsets[body] = bound on the distance of that body's frame from the root
    offsets = {}

    def offset(body_name):
        if body_name in offsets:
            return offsets[body_name]
        joint = parent_joint.get(body_name)
        if joint is None:
            offsets[body_name] = 0.0
            return 0.0
        joint_type = joint.get("type")
        if joint_type in _UNBOUNDED_JOINT_TYPES:
            raise ValueError(
                "joint {!r} is {}, so link {!r} can move arbitrarily far".format(
                    joint.get("name"), joint_type, body_name))
        parent_body, parent_T = body(joint.find("parent").get("link"))
        length = float(np.linalg.norm((parent_T @ parse_origin(joint))[:3, 3]))
        if joint_type == "prismatic":
            limit = joint.find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise ValueError(
                    "prismatic joint {!r} has no lower/upper limit".format(joint.get("name")))
            length += max(abs(float(limit.get("lower"))), abs(float(limit.get("upper"))))
        result = offset(parent_body) + length
        offsets[body_name] = result
        return result

    reach = None
    for link in root.findall("link"):
        points = _link_collision_points(link, mesh_loader)
        if points is None:
            continue
        body_name, T = body(link.get("name"))
        in_body = points @ T[:3, :3].T + T[:3, 3]
        r = offset(body_name) + float(np.linalg.norm(in_body, axis=1).max())
        reach = r if reach is None else max(reach, r)
    return reach


def gz_spawn_height(urdf, clearance=0.01, any_pose=False, mesh_loader=None):
    """Height to spawn a robot at so its collision geometry clears the ground.

    Parameters
    ----------
    urdf : str or Path
        URDF file, or its XML text.
    clearance : float
        Gap left between the geometry and the ground, in metres.
    any_pose : bool
        False clears the ground at the zero pose only: right for a robot
        that stands or falls onto the ground.  True clears it for every
        joint value (see :func:`collision_reach`): right for a robot fixed
        to the world, whose links would otherwise be driven into the
        ground plane by its own motion.
    mesh_loader : callable, optional
        See :func:`lowest_collision_height`.

    Returns
    -------
    float
        Spawn height of the root link in metres, rounded to 0.1 mm; 0.0
        when no collision geometry was readable or the zero pose already
        clears the ground.
    """
    if any_pose:
        reach = collision_reach(urdf, mesh_loader=mesh_loader)
        if reach is None:
            return 0.0
        return round(math.ceil((reach + clearance) * 1e4) / 1e4, 4)
    lowest = lowest_collision_height(urdf, mesh_loader=mesh_loader)
    if lowest is None or lowest >= 0.0:
        return 0.0
    return round(-lowest + clearance, 4)

"""
Spawn heights that keep a robot's collision geometry off the ground.

A robot spawned at ``z = 0`` in a simulator with a ground plane usually
starts with some collision geometry below it.  A physics engine then
pushes the two apart, which for a robot fixed to the world can drive the
joints far out of range.  These helpers compute, from a URDF's collision
geometry, how high to spawn the root link instead.
"""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# Joint types whose child can move arbitrarily far from the parent.
_UNBOUNDED_JOINT_TYPES = ("floating", "planar")


def _collision_points(collision, base_path):
    """Points spanning one ``<collision>`` geometry in its own frame, or None.

    Meshes are resolved and loaded the way
    :func:`skrobot.urdf.link_origins.geometry_centroid` does it.
    """
    from skrobot.utils.urdf import get_filename
    from skrobot.utils.urdf import load_meshes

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
    filename = get_filename(str(base_path), mesh.get("filename"))
    if filename is None:
        return None
    meshes = load_meshes(filename)
    if not meshes:
        return None
    scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
    return np.vstack([np.asarray(m.vertices) for m in meshes]) * scale


def _link_collision_points(link, base_path):
    """Every collision point of ``link`` in the link frame, or None."""
    from skrobot.utils.urdf import parse_origin

    chunks = []
    for collision in link.findall("collision"):
        points = _collision_points(collision, base_path)
        if points is None:
            continue
        mat = parse_origin(collision)
        chunks.append(points @ mat[:3, :3].T + mat[:3, 3])
    if not chunks:
        return None
    return np.vstack(chunks)


def lowest_collision_height(urdf_path):
    """Lowest z of any collision geometry at the zero pose, or None if unknown.

    Every joint is taken at zero, which is the pose the generated Gazebo
    launch starts in (``initial_positions.yaml``).

    Parameters
    ----------
    urdf_path : str or Path
        URDF file. Relative and ``package://`` mesh paths are resolved from
        its directory.

    Returns
    -------
    float or None
        Height in metres, in the frame of the URDF's root link.
    """
    from skrobot.assembly.module_assembly import RobotAssembly

    urdf_path = Path(urdf_path)
    root = ET.parse(str(urdf_path)).getroot()
    link_to_world = RobotAssembly._link_transforms(root)
    lowest = None
    for link in root.findall("link"):
        points = _link_collision_points(link, urdf_path.parent)
        if points is None:
            continue
        mat = link_to_world[link.get("name")]
        z = float((points @ mat[:3, :3].T + mat[:3, 3])[:, 2].min())
        lowest = z if lowest is None else min(lowest, z)
    return lowest


def collision_reach(urdf_path):
    """Upper bound on how far any collision point gets from the root link's origin.

    The bound holds for every joint value: along each chain it adds the
    length of every joint's origin offset, the largest travel of every
    prismatic joint and the farthest collision point of the link, so it
    does not depend on how revolute joints are turned.

    Parameters
    ----------
    urdf_path : str or Path
        URDF file. Relative and ``package://`` mesh paths are resolved from
        its directory.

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
    urdf_path = Path(urdf_path)
    root = ET.parse(str(urdf_path)).getroot()
    child_joint = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            child_joint[child.get("link")] = joint

    offsets = {}

    def offset(link_name):
        if link_name in offsets:
            return offsets[link_name]
        joint = child_joint.get(link_name)
        if joint is None:
            offsets[link_name] = 0.0
            return 0.0
        joint_type = joint.get("type")
        if joint_type in _UNBOUNDED_JOINT_TYPES:
            raise ValueError(
                "joint {!r} is {}, so link {!r} can move arbitrarily far".format(
                    joint.get("name"), joint_type, link_name))
        origin = joint.find("origin")
        xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
        length = float(np.linalg.norm([float(v) for v in xyz.split()]))
        if joint_type == "prismatic":
            limit = joint.find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise ValueError(
                    "prismatic joint {!r} has no lower/upper limit".format(joint.get("name")))
            length += max(abs(float(limit.get("lower"))), abs(float(limit.get("upper"))))
        result = offset(joint.find("parent").get("link")) + length
        offsets[link_name] = result
        return result

    reach = None
    for link in root.findall("link"):
        points = _link_collision_points(link, urdf_path.parent)
        if points is None:
            continue
        r = offset(link.get("name")) + float(np.linalg.norm(points, axis=1).max())
        reach = r if reach is None else max(reach, r)
    return reach


def gz_spawn_height(urdf_path, clearance=0.01, any_pose=False):
    """Height to spawn a robot at so its collision geometry clears the ground.

    Parameters
    ----------
    urdf_path : str or Path
        URDF file. Relative and ``package://`` mesh paths are resolved from
        its directory.
    clearance : float
        Gap left between the geometry and the ground, in metres.
    any_pose : bool
        False clears the ground at the zero pose only: right for a robot
        that stands or falls onto the ground.  True clears it for every
        joint value (see :func:`collision_reach`): right for a robot fixed
        to the world, whose links would otherwise be driven into the
        ground plane by its own motion.

    Returns
    -------
    float
        Spawn height of the root link in metres, rounded to 0.1 mm; 0.0
        when no collision geometry was readable or the zero pose already
        clears the ground.
    """
    if any_pose:
        reach = collision_reach(urdf_path)
        if reach is None:
            return 0.0
        return round(math.ceil((reach + clearance) * 1e4) / 1e4, 4)
    lowest = lowest_collision_height(urdf_path)
    if lowest is None or lowest >= 0.0:
        return 0.0
    return round(-lowest + clearance, 4)

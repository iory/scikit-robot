"""Move a link, with its whole subtree, under a different parent link.

:func:`reparent_link` edits only the joint whose child is the moved link: its
``<parent>`` is replaced and its ``<origin>`` is recomputed so that, with every
joint at zero, the moved link -- and therefore everything below it -- keeps its
world pose.  The joint keeps its name, type, axis, limits, dynamics and mimic
settings.

The axis needs no rewriting.  It is expressed in the joint frame, which is the
child link's frame at zero, and that frame keeps its world pose, so the axis
still points the same way in the world.  A revolute joint therefore rotates the
moved link about the same world line before and after; only what the joint is
carried by changes.

Poses are preserved at the zero configuration only.  Once a joint that used to
lie between the moved link and the root (and no longer does) is moved, the
moved subtree no longer follows it -- which is the point of reparenting.
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


__all__ = [
    'reparent_link',
    'reparent_link_file',
]

# components smaller than this are written as exact zeros, so a round trip
# through matrices does not leave 1e-17 noise in the document
_ZERO_TOL = 1e-12


def _fmt(value):
    """Format a number for an ``<origin>`` attribute.

    Uses the shortest representation that round-trips, and folds values
    within ``_ZERO_TOL`` of zero (including ``-0.0``) to ``0``.
    """
    if abs(value) < _ZERO_TOL:
        return '0'
    return repr(float(value))


def _parse_vector(text, default):
    """Parse a whitespace-separated triple, using ``default`` when absent."""
    if text is None:
        return np.array(default, dtype=np.float64)
    values = [float(v) for v in text.split()]
    if len(values) != 3:
        raise ValueError(
            "Expected three numbers, got '{}'".format(text))
    return np.array(values, dtype=np.float64)


def _origin_matrix(element):
    """Homogeneous transform of an element's ``<origin>`` child.

    URDF ``rpy`` is roll, pitch, yaw about the fixed X, Y, Z axes, which is
    scipy's extrinsic ``'xyz'`` convention.
    """
    T = np.eye(4)
    origin = element.find('origin')
    if origin is None:
        return T
    xyz = _parse_vector(origin.get('xyz'), (0.0, 0.0, 0.0))
    rpy = _parse_vector(origin.get('rpy'), (0.0, 0.0, 0.0))
    T[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def _set_origin(element, T):
    """Write ``T`` into an element's ``<origin>``, creating it if needed.

    A newly created ``<origin>`` is inserted as the first child, where URDF
    authors conventionally put it.
    """
    origin = element.find('origin')
    if origin is None:
        origin = ET.Element('origin')
        element.insert(0, origin)
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler('xyz')
    origin.set('xyz', ' '.join(_fmt(v) for v in T[:3, 3]))
    origin.set('rpy', ' '.join(_fmt(v) for v in rpy))


def _kinematic_maps(root):
    """Index the tree.

    Returns
    -------
    link_names : list of str
        Names of all ``<link>`` elements, in document order.
    parent_joint : dict
        Maps a child link name to the ``<joint>`` element whose child it is.
    children : dict
        Maps a link name to the names of its child links.
    """
    link_names = [link.get('name') for link in root.findall('link')]
    parent_joint = {}
    children = {name: [] for name in link_names}
    for joint in root.findall('joint'):
        parent = joint.find('parent')
        child = joint.find('child')
        if parent is None or child is None:
            continue
        parent_name = parent.get('link')
        child_name = child.get('link')
        parent_joint[child_name] = joint
        children.setdefault(parent_name, []).append(child_name)
    return link_names, parent_joint, children


def _world_pose(link_name, parent_joint):
    """World pose of a link with every joint at zero.

    At zero, a child link's frame coincides with its joint frame, so the pose
    is the product of joint origins from the root down to the link.
    """
    chain = []
    visited = set()
    current = link_name
    while current in parent_joint:
        if current in visited:
            raise ValueError(
                "Kinematic loop detected at link '{}'".format(current))
        visited.add(current)
        joint = parent_joint[current]
        chain.append(joint)
        current = joint.find('parent').get('link')
    T = np.eye(4)
    for joint in reversed(chain):
        T = T @ _origin_matrix(joint)
    return T


def _descendants(link_name, children):
    """All links below ``link_name`` (not including it)."""
    found = set()
    stack = list(children.get(link_name, []))
    while stack:
        name = stack.pop()
        if name in found:
            continue
        found.add(name)
        stack.extend(children.get(name, []))
    return found


def _rename_joint(root, joint, new_name):
    """Rename a joint and the references to it that URDF itself defines.

    Updates ``<mimic joint>`` of other joints and ``<transmission><joint
    name>``.  References outside the URDF schema (e.g. ``<gazebo
    reference>`` blocks or ros2_control tags) are left untouched.
    """
    old_name = joint.get('name')
    for other in root.findall('joint'):
        if other is not joint and other.get('name') == new_name:
            raise ValueError(
                "A joint named '{}' already exists".format(new_name))
    joint.set('name', new_name)
    for other in root.findall('joint'):
        mimic = other.find('mimic')
        if mimic is not None and mimic.get('joint') == old_name:
            mimic.set('joint', new_name)
    for transmission in root.findall('transmission'):
        for tjoint in transmission.findall('joint'):
            if tjoint.get('name') == old_name:
                tjoint.set('name', new_name)


def reparent_link(root, link_name, new_parent, joint_name=None):
    """Move a link and its subtree under another parent, in place.

    The joint whose child is ``link_name`` gets ``<parent link>`` set to
    ``new_parent`` and its ``<origin>`` replaced by
    ``inv(T_world(new_parent)) @ T_world(link_name)``, both evaluated with
    every joint at zero.  Every link therefore keeps its world pose at the
    zero configuration.  Type, axis, limits, dynamics, calibration, safety
    controller and mimic settings are kept as they are: the joint frame keeps
    its world pose, so the axis (expressed in that frame) still points the
    same way in the world.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The ``<robot>`` element, modified in place.
    link_name : str
        Link to move.  Its descendants move with it.
    new_parent : str
        Link to hang ``link_name`` under.
    joint_name : str, optional
        New name for the moved joint.  ``None`` (the default) keeps the
        current name.  ``<mimic>`` and ``<transmission>`` references to the
        joint are renamed along with it.

    Returns
    -------
    joint : xml.etree.ElementTree.Element
        The edited ``<joint>`` element.

    Raises
    ------
    ValueError
        If either link does not exist, if ``link_name`` is the root link
        (it has no parent joint to move), if ``new_parent`` is
        ``link_name`` itself or one of its descendants (which would form a
        cycle), or if ``joint_name`` is already used by another joint.

    Examples
    --------
    >>> import xml.etree.ElementTree as ET
    >>> from skrobot.urdf import reparent_link
    >>> root = ET.fromstring('''<robot name="r">
    ...   <link name="base"/><link name="a"/><link name="b"/>
    ...   <joint name="j_a" type="fixed">
    ...     <origin xyz="1 0 0"/><parent link="base"/><child link="a"/>
    ...   </joint>
    ...   <joint name="j_b" type="fixed">
    ...     <origin xyz="0 2 0"/><parent link="base"/><child link="b"/>
    ...   </joint>
    ... </robot>''')
    >>> joint = reparent_link(root, 'b', 'a')
    >>> joint.find('parent').get('link')
    'a'
    >>> joint.find('origin').get('xyz')
    '-1.0 2.0 0'
    """
    link_names, parent_joint, children = _kinematic_maps(root)
    for name in (link_name, new_parent):
        if name not in link_names:
            raise ValueError(
                "Link '{}' not found in URDF".format(name))
    if link_name not in parent_joint:
        raise ValueError(
            "Link '{}' is the root link and has no parent joint to "
            "move".format(link_name))
    if new_parent == link_name:
        raise ValueError(
            "Cannot make link '{}' its own parent".format(link_name))
    if new_parent in _descendants(link_name, children):
        raise ValueError(
            "Cannot move link '{}' under its descendant '{}': this would "
            "create a kinematic cycle".format(link_name, new_parent))

    joint = parent_joint[link_name]
    if joint_name is not None and joint_name != joint.get('name'):
        _rename_joint(root, joint, joint_name)
    if joint.find('parent').get('link') == new_parent:
        return joint

    T_link = _world_pose(link_name, parent_joint)
    T_parent = _world_pose(new_parent, parent_joint)
    _set_origin(joint, np.linalg.inv(T_parent) @ T_link)
    joint.find('parent').set('link', new_parent)
    return joint


def reparent_link_file(input_path, moves, output_path=None):
    """Apply :func:`reparent_link` to a URDF file.

    Parameters
    ----------
    input_path : str
        URDF to read.
    moves : list of tuple
        ``(link_name, new_parent)`` or ``(link_name, new_parent,
        joint_name)`` tuples, applied in order.  Each move sees the result
        of the previous ones.
    output_path : str, optional
        Where to write.  Defaults to ``input_path``, editing it in place.

    Returns
    -------
    joint_names : list of str
        Name of the moved joint for each move, after any renaming.

    Raises
    ------
    ValueError
        As :func:`reparent_link`.  Nothing is written when any move fails.
    """
    tree = ET.parse(input_path)
    root = tree.getroot()
    joint_names = []
    for move in moves:
        if len(move) not in (2, 3):
            raise ValueError(
                "Each move must be (link, new_parent) or "
                "(link, new_parent, joint_name), got {!r}".format(move))
        joint = reparent_link(root, *move)
        joint_names.append(joint.get('name'))
    tree.write(output_path or input_path,
               encoding='utf-8', xml_declaration=True)
    return joint_names

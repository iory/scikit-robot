"""Batch IK through planar and floating joints.

The batch IK solvers model a chain of single-DoF joints: one value per
link. A joint with several (:class:`~skrobot.model.joint.MultiDoFJoint`)
is, by its :meth:`~skrobot.model.joint.MultiDoFJoint.components`, that
many single-DoF motions done in turn, each in the frame the earlier ones
left -- which is what a serial chain of single-DoF joints is. So for the
solve each such joint in the chain is replaced by that chain, and the
solution entries of its joints are written to the joint's entries of the
angle vector.

The replacement is undone afterwards, leaving the model (its link tree,
poses and joints) as it was.
"""

import numpy as np

from skrobot.coordinates import Coordinates
from skrobot.model.joint import LinearJoint
from skrobot.model.joint import MultiDoFJoint
from skrobot.model.joint import RotationalJoint
from skrobot.model.link import Link


def has_multi_dof_joint(link_lists):
    """Whether a link of ``link_lists`` hangs from a multi-DoF joint.

    Parameters
    ----------
    link_lists : list[list[skrobot.model.Link]]
    """
    return any(isinstance(link.joint, MultiDoFJoint)
               for links in link_lists for link in links)


def split_multi_dof_joints(robot, link_lists):
    """Replace each multi-DoF joint in ``link_lists`` by single-DoF joints.

    Parameters
    ----------
    robot : skrobot.model.RobotModel
        Owner of the joints; gives each joint's angle-vector entries.
    link_lists : list[list[skrobot.model.Link]]
        The chains to solve. Not modified.

    Returns
    -------
    state : dict
        ``'link_lists'``: the chains with each split joint's link ``L``
        replaced by its new links followed by ``L``;
        ``'av_index'``: ``{id(joint): angle-vector index}`` for the new
        joints; and what :func:`restore_multi_dof_joints` needs.

    Raises
    ------
    ValueError
        If a multi-DoF joint is not one of ``robot.joint_list``: its
        solution would have nowhere to go.
    """
    targets = []
    seen = set()
    for links in link_lists:
        for link in links:
            if isinstance(link.joint, MultiDoFJoint) \
                    and id(link) not in seen:
                seen.add(id(link))
                # raises before anything is changed
                targets.append(
                    (link, robot.angle_vector_index(link.joint)))
    splits = []
    av_index = {}
    replacement = {}
    try:
        for link, start in targets:
            split = _split(link)
            splits.append(split)
            for k, joint in enumerate(split['joints']):
                av_index[id(joint)] = start + k
            replacement[id(link)] = split['links'] + [link]
    except Exception:
        restore_multi_dof_joints({'splits': splits})
        raise
    new_lists = [
        [new for link in links
         for new in replacement.get(id(link), [link])]
        for links in link_lists]
    return {'link_lists': new_lists, 'av_index': av_index,
            'splits': splits}


def restore_multi_dof_joints(state):
    """Undo :func:`split_multi_dof_joints`."""
    for split in reversed(state['splits']):
        _restore(split)


def _split(link):
    joint = link.joint
    parent = joint.parent_link
    q = np.array(joint.joint_angle(), dtype=np.float64)
    components = joint.components()
    n = len(components)
    lower = np.broadcast_to(joint.min_angle, (n,))
    upper = np.broadcast_to(joint.max_angle, (n,))
    velocity = np.broadcast_to(joint.max_joint_velocity, (n,))

    # What restoring puts back as it was: the arrays of link's local pose
    # are the ones the joint last wrote, so the joint does not take the
    # link for moved by something else.
    split = {
        'link': link, 'joint': joint, 'parent': parent,
        'rotation': link._rotation, 'translation': link._translation,
        'descendant_index': parent._descendants.index(link),
        'child_index': parent._child_links.index(link),
        'parent_link': link._parent_link,
    }

    # The new links, all at the joint frame (every component at zero),
    # and link there too, under the last of them.
    links = []
    above = parent
    for k in range(n - 1):
        new = Link(name='{}__{}_link'.format(joint.name, k))
        above.assoc(new, relative_coords=(
            joint.default_coords if k == 0 else Coordinates()))
        links.append(new)
        above = new
    above.assoc(link, relative_coords=Coordinates(), force=True)
    split['links'] = links

    joints = []
    for k, (kind, axis) in enumerate(components):
        cls = LinearJoint if kind == 'linear' else RotationalJoint
        above = parent if k == 0 else links[k - 1]
        below = link if k == n - 1 else links[k]
        new_joint = cls(
            axis=np.asarray(axis, dtype=np.float64),
            parent_link=above, child_link=below,
            name='{}__{}'.format(joint.name, k),
            min_angle=float(lower[k]), max_angle=float(upper[k]),
            max_joint_velocity=float(velocity[k]))
        joints.append(new_joint)
    split['joints'] = joints

    # Wire the link tree as the link lists are walked: parent -> new
    # links -> link.
    chain = [parent] + links + [link]
    parent._child_links[split['child_index']] = chain[1]
    for k, new_joint in enumerate(joints):
        above, below = chain[k], chain[k + 1]
        below._parent_link = above
        below.joint = new_joint
        if above is not parent:
            above.add_child_link(below)

    # The joint's value, now held by the new joints.
    for new_joint, value in zip(joints, q):
        new_joint.joint_angle(float(value))
    return split


def _restore(split):
    link = split['link']
    parent = split['parent']
    link.joint = split['joint']
    link._parent_link = split['parent_link']
    parent._child_links[split['child_index']] = link
    # Back under parent, where it was in its descendants, with the very
    # arrays it had.
    link.parent = parent
    parent._descendants.insert(split['descendant_index'], link)
    link._rotation = split['rotation']
    link._translation = split['translation']
    link._changed = False
    link.changed()
    for new in split['links']:
        if new.parent is not None and new in new.parent._descendants:
            new.parent._descendants.remove(new)
        new._parent = None
        new._child_links = []

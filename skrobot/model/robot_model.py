import difflib
import inspect
import io
import itertools
from logging import getLogger
import math
import os
import sys
import tempfile
import warnings

import numpy as np
import numpy.linalg as LA
from ordered_set import OrderedSet

from skrobot._lazy_imports import _lazy_trimesh
from skrobot.coordinates import CascadedCoords
from skrobot.coordinates import convert_to_axis_vector
from skrobot.coordinates import Coordinates
from skrobot.coordinates import make_coords
from skrobot.coordinates import make_matrix
from skrobot.coordinates import midpoint
from skrobot.coordinates import normalize_vector
from skrobot.coordinates import orient_coords_to_axis
from skrobot.coordinates.math import convert_legacy_axis_to_mask
from skrobot.coordinates.math import cross_product
from skrobot.coordinates.math import jacobian_inverse
from skrobot.coordinates.math import matrix2ypr
from skrobot.coordinates.math import normalize_mask
from skrobot.coordinates.math import quaternion2matrix
from skrobot.coordinates.math import rotation_matrix_to_axis_angle_vector
from skrobot.coordinates.math import rpy2quaternion
from skrobot.coordinates.math import select_by_mask
from skrobot.coordinates.math import skew_symmetric_matrix
from skrobot.kinematics.differentiable import _reject_multi_dof_joints
from skrobot.model._batch_ik_split import has_multi_dof_joint
from skrobot.model._batch_ik_split import restore_multi_dof_joints
from skrobot.model._batch_ik_split import split_multi_dof_joints
from skrobot.model.joint import calc_target_joint_dimension
from skrobot.model.joint import calc_target_joint_dimension_from_link_list
from skrobot.model.joint import FixedJoint
from skrobot.model.joint import FloatingJoint
from skrobot.model.joint import joint_angle_limit_nspace
from skrobot.model.joint import joint_angle_limit_weight
from skrobot.model.joint import LinearJoint
from skrobot.model.joint import MultiDoFJoint
from skrobot.model.joint import PlanarJoint
from skrobot.model.joint import RotationalJoint
from skrobot.model.link import find_link_path
from skrobot.model.link import Link
from skrobot.utils import urdf
from skrobot.utils.listify import listify
from skrobot.utils.urdf import enable_mesh_cache
from skrobot.utils.urdf import URDF


try:
    from skrobot.utils.visualization import auto_ik_hook
except ImportError:
    auto_ik_hook = None

logger = getLogger(__name__)


def _count_dim(mask):
    mask = np.asarray(mask)
    return int(np.sum(mask))


def _is_single_mask(val):
    if isinstance(val, np.ndarray):
        return val.ndim == 1 and len(val) == 3
    if isinstance(val, list) and len(val) == 3:
        return all(isinstance(x, (int, float, np.integer, np.floating))
                   for x in val)
    return False


def _is_resolved_mask_list(val):
    """Return True if ``val`` is already a list of 3-element mask ndarrays.

    Used by ``inverse_kinematics_loop`` to skip mask re-resolution on
    iterations where the outer caller has already resolved them.
    """
    if not isinstance(val, list):
        return False
    if len(val) == 0:
        return False
    first = val[0]
    return isinstance(first, np.ndarray) and first.shape == (3,)


def _angle_vector_slots(joint_list):
    """Where each joint's entries sit in an angle vector.

    The one place the angle-vector layout is decided; everything that
    reads or writes an angle vector (``angle_vector``, the joint limit
    vectors, the joint limit table) goes through it.

    A joint takes ``joint_dof`` entries, except a fixed joint put in a
    joint_list, which keeps one (always 0) as it always has. This is not
    the Jacobian column layout (:func:`calc_target_joint_dimension`), in
    which a fixed joint takes no column.

    Parameters
    ----------
    joint_list : list of Joint

    Returns
    -------
    slots : list of (Joint, int, int)
        ``(joint, start, stop)``: the joint's entries are
        ``av[start:stop]``. ``stop - start > 1`` exactly for a joint
        whose value is a vector.
    """
    slots = []
    start = 0
    for joint in joint_list:
        stop = start + max(joint.joint_dof, 1)
        slots.append((joint, start, stop))
        start = stop
    return slots


def _angle_vector_length(joint_list):
    """Length of the angle vector of ``joint_list``."""
    return sum(max(j.joint_dof, 1) for j in joint_list)


class CascadedLink(CascadedCoords):

    def __init__(self,
                 link_list=None,
                 joint_list=None,
                 *args, **kwargs):
        super(CascadedLink, self).__init__(*args, **kwargs)
        self.link_list = link_list or []
        self.joint_list = joint_list or []
        self.bodies = []
        self.collision_avoidance_link_list = []
        self.end_coords_list = []
        self.joint_angle_limit_weight_maps = {}

        self._collision_manager = None
        self._relevance_predicate_table = None

    def _compute_relevance_predicate_table(self, joint_list=None,
                                           link_list=None):
        if joint_list is None:
            joint_list = self.joint_list
        if link_list is None:
            link_list = self.link_list
        relevance_predicate_table = {}
        for joint in joint_list:
            for link in link_list:
                key = (joint, link)
                relevance_predicate_table[key] = False

        def inner_recursion(joint, link):
            key = (joint, link)
            relevance_predicate_table[key] = True
            is_no_childlen = len(link._child_links) == 0
            if is_no_childlen:
                return
            for clink in link._child_links:
                inner_recursion(joint, clink)

        for joint in joint_list:
            link = joint.child_link
            inner_recursion(joint, link)
        return relevance_predicate_table

    def _is_relevant(self, joint, something):
        """check if `joint` affects `something`

        `something` must be at least CascadedCoords and must be
        connected to this CascadedLink. Otherwirse, this method
        raise AssertionError. If `something` is a descendant of `joint`,
        which means movement of `joint` affects `something`, thus
        this method returns `True`. Otherwise returns `False`.
        """
        assert isinstance(something, CascadedCoords), \
            "input must be at least a cascaded coords"
        # Walk the parent chain iteratively instead of via a
        # recursive inner function redefined on each call.
        link = something
        while link is not None and not isinstance(link, Link):
            link = link.parent
        assert link is not None, "input is not connected to the robot"
        return self._relevance_predicate_table.get((joint, link), False)

    @staticmethod
    def _resolve_to_link(something):
        """Walk up to the nearest ``Link`` ancestor (or ``None``)."""
        link = something
        while link is not None and not isinstance(link, Link):
            link = link.parent
        return link

    def _relevance_allows(self, joint, target_link):
        """Relevance test that trusts membership for out-of-table joints.

        Returns the relevance-table verdict for ``(joint, target_link)`` when
        that pair is known -- i.e. ``joint`` is one of the robot's joints and
        ``target_link`` one of its links -- exactly matching
        :meth:`_is_relevant`.  For joints or links absent from the table
        (e.g. virtual/contact joints added outside ``self.joint_list``) there
        is no relevance information, so it returns ``True`` and defers to the
        caller-supplied membership list.  This is what makes the relevance
        net a *superset* of :meth:`_is_relevant`: identical for robot joints,
        permissive for genuinely-unknown joints.
        """
        table = self._relevance_predicate_table
        if table is None or target_link is None:
            return True
        verdict = table.get((joint, target_link))
        # Out-of-table (None) -> trust membership; otherwise the (boolean)
        # verdict.  ``bool(...)`` normalises any verdict type so single- and
        # multi-target paths agree.
        return verdict is None or bool(verdict)

    @staticmethod
    def _link_list_from_joint_list(joint_list):
        """Convert a ``joint_list`` into the equivalent ``link_list``.

        Inverse kinematics actuates joints, but the public API has
        historically been expressed in terms of ``link_list`` (every link
        contributes ``link.joint``).  A ``joint_list`` is the more direct
        way to say "these are the joints to move", so this helper maps each
        joint to its ``child_link`` -- the inverse of the ``link.joint``
        lookup the IK internals rely on (``joint.child_link.joint is
        joint``).

        Both the flat single-chain form (``[joint, ...]``) and the nested
        multi-end-effector form (``[[joint, ...], ...]``) are supported,
        mirroring how ``link_list`` itself may be flat or nested.

        Parameters
        ----------
        joint_list : list[skrobot.model.Joint] or list[list] or None
            Joints to actuate.  ``None`` is passed through unchanged.

        Returns
        -------
        list or None
            The equivalent ``link_list`` (nested when ``joint_list`` is
            nested), or ``None`` when ``joint_list`` is ``None``.
        """
        if joint_list is None:
            return None
        if len(joint_list) > 0 and isinstance(joint_list[0], list):
            return [[joint.child_link for joint in jl] for jl in joint_list]
        return [joint.child_link for joint in joint_list]

    @staticmethod
    def _resolve_link_list_arg(link_list, joint_list):
        """Resolve the ``link_list``/``joint_list`` pair to a ``link_list``.

        ``joint_list`` is an alternative spelling of ``link_list`` that names
        the actuated joints directly.  The two are mutually exclusive.

        Parameters
        ----------
        link_list : list or None
            Links to use for IK, or ``None``.
        joint_list : list or None
            Joints to actuate, or ``None``.

        Returns
        -------
        list or None
            ``link_list`` when ``joint_list`` is ``None``, otherwise the
            ``link_list`` derived from ``joint_list``.

        Raises
        ------
        ValueError
            If both ``link_list`` and ``joint_list`` are given.
        """
        if joint_list is None:
            return link_list
        if link_list is not None:
            raise ValueError(
                'Specify either link_list or joint_list, not both.')
        return CascadedLink._link_list_from_joint_list(joint_list)

    @staticmethod
    def _actuated_dof(link_list):
        """Total actuated DoF of ``link_list`` (flat or nested).

        Counts ``link.joint.joint_dof`` over every link, treating links with
        no joint (or a zero-DoF joint) as contributing nothing.  ``None`` and
        the empty list count as zero.
        """
        if not link_list:
            return 0
        if isinstance(link_list[0], list):
            links = itertools.chain.from_iterable(link_list)
        else:
            links = link_list
        dof = 0
        for link in links:
            joint = getattr(link, 'joint', None)
            if joint is not None:
                dof += joint.joint_dof
        return dof

    def _apply_invariant_joint_list(self, link_list, invariant_joint_list):
        """Hold ``invariant_joint_list`` fixed by removing them from IK.

        Inverse kinematics actuates exactly the joints reachable through
        ``link_list`` (each ``link.joint``).  ``invariant_joint_list`` names
        joints that must stay fixed during the solve, so this subtracts the
        corresponding links from ``link_list``.  The remaining links are the
        actuated joints; the named joints are held fixed.

        This is a pure filter; validation that something remains to actuate
        is done by the caller (so it can account for ``use_base`` adding base
        DoFs).

        Parameters
        ----------
        link_list : list or None
            The actuated links (flat or nested), or ``None`` to mean the
            whole-body default ``self.link_list``.
        invariant_joint_list : list[skrobot.model.Joint] or None
            Joints to hold fixed.  ``None`` or empty leaves ``link_list``
            unchanged.

        Returns
        -------
        list or None
            The actuated ``link_list`` with invariant-joint links removed,
            preserving the flat/nested shape of the input.  ``None`` passes
            through unchanged when ``invariant_joint_list`` is empty.
        """
        if not invariant_joint_list:
            return link_list
        if link_list is None:
            link_list = self.link_list
        invariant_ids = set(id(joint) for joint in invariant_joint_list)

        def keep(link):
            joint = getattr(link, 'joint', None)
            return joint is None or id(joint) not in invariant_ids

        if len(link_list) > 0 and isinstance(link_list[0], list):
            return [[link for link in sub if keep(link)]
                    for sub in link_list]
        return [link for link in link_list if keep(link)]

    @staticmethod
    def _reorder_link_lists_for_move_targets(link_lists, move_targets):
        """Reorder ``link_lists`` so entry ``i`` is the chain whose kinematic
        descendants include ``move_targets[i]``.

        Multi-end-effector IK requires ``link_lists[i]`` to correspond to
        ``move_targets[i]`` because the per-task Jacobian is computed along
        ``link_lists[i]`` but the position/orientation error is measured on
        ``move_targets[i]``.  If a caller passes them in different orders
        the solver silently converges to a wrong joint configuration (the
        errors get projected through mismatched Jacobians).  Detect this
        case and fix it automatically, so the caller only has to supply
        the right *set* of chains and the right *set* of end-effectors.

        A chain matches a move_target when at least one link in the chain
        appears on the parent path from the move_target back to the root.
        If the match is ambiguous (more than one candidate chain per
        move_target, or two move_targets mapping to the same chain) the
        original ``link_lists`` is returned unchanged so existing
        validation paths can emit their usual error.
        """
        if not isinstance(link_lists, list) or len(link_lists) < 2:
            return link_lists
        if (not isinstance(move_targets, list)
                or len(move_targets) != len(link_lists)):
            return link_lists
        if not all(isinstance(ll, list) for ll in link_lists):
            return link_lists

        def ancestor_id_set(mt):
            ids = set()
            cur = mt
            # Guard against circular parent links (shouldn't happen but we
            # don't want the helper to hang if the graph is malformed).
            for _ in range(4096):
                if cur is None:
                    break
                ids.add(id(cur))
                cur = getattr(cur, 'parent', None)
            return ids

        n = len(link_lists)
        # A link shared across multiple chains (e.g. a virtual base joint
        # injected by use_base, which prepends root_link to every sub-chain)
        # cannot discriminate move_targets, so filter those out before
        # matching.
        occurrences = {}
        for ll in link_lists:
            for link in ll:
                occurrences[id(link)] = occurrences.get(id(link), 0) + 1
        unique_link_ids = [
            {id(link) for link in ll if occurrences[id(link)] == 1}
            for ll in link_lists
        ]

        matches = []
        for mt in move_targets:
            ancestor_ids = ancestor_id_set(mt)
            candidates = [j for j, ids in enumerate(unique_link_ids)
                          if ancestor_ids & ids]
            if len(candidates) != 1:
                return link_lists
            matches.append(candidates[0])

        if sorted(matches) != list(range(n)):
            return link_lists
        if matches == list(range(n)):
            return link_lists

        # Debug-level because the reorder is an intentional transparency
        # feature: callers often pass a fixed link_list while move_target
        # cycles (e.g. alternating stance/swing), and they should not see a
        # warning on every step for that legitimate usage.
        logger.debug(
            'inverse_kinematics: reordered link_list via kinematic-chain '
            'membership to match move_target order '
            '(move_target[i] -> link_list[%s]).',
            matches)
        return [link_lists[matches[i]] for i in range(n)]

    def _resolve_mask_params(self, position_mask, rotation_mask, rotation_mirror):
        """Resolve mask parameters to normalized format.

        Parameters
        ----------
        position_mask : str, bool, list, numpy.ndarray, or None
            Specifies which position axes to constrain.
        rotation_mask : str, bool, list, numpy.ndarray, or None
            Specifies which rotation axes to constrain.
        rotation_mirror : str or None
            Mirror axis for rotation.

        Returns
        -------
        position_mask : numpy.ndarray
            3-element mask array (1=constrained, 0=free).
        rotation_mask : numpy.ndarray
            3-element mask array (1=constrained, 0=free).
        rotation_mirror : str or None
            Mirror axis if specified.
        """
        def _is_resolved_mask_list(val):
            """Check if val is already a list of mask arrays."""
            if not isinstance(val, list):
                return False
            if len(val) == 0:
                return False
            first = val[0]
            return isinstance(first, np.ndarray) and first.shape == (3,)

        # If masks are already resolved (list of 3-element arrays), return as-is
        if _is_resolved_mask_list(position_mask) and _is_resolved_mask_list(rotation_mask):
            return position_mask, rotation_mask, rotation_mirror

        # Normalize masks
        if position_mask is not None:
            position_mask = normalize_mask(position_mask)
        else:
            position_mask = np.array([1, 1, 1])

        if rotation_mask is not None:
            rotation_mask = normalize_mask(rotation_mask)
        else:
            rotation_mask = np.array([1, 1, 1])

        # When rotation_mirror is specified, we need full 3 rotation dimensions
        # for Jacobian computation to handle 180-degree flips
        if rotation_mirror is not None:
            rotation_mask = np.array([1, 1, 1])

        return position_mask, rotation_mask, rotation_mirror

    def angle_vector(self, av=None, return_av=None):
        """Get or set joint angle vector.

        This is the core function for joint angle manipulation. If av is provided,
        it updates the angles of all joints. Joint limits are automatically enforced
        when setting angles.

        Parameters
        ----------
        av : numpy.ndarray or None
            Joint angle vector to set. If None, returns current joint angles.
            Values that violate joint limits are automatically clipped to valid range.
        return_av : numpy.ndarray or None
            Pre-allocated array to store the result. If None, creates a new array.
            This can improve performance when called repeatedly in optimization loops.

        Returns
        -------
        return_av : numpy.ndarray
            Current joint angle vector. Shape is (n_joints,) where n_joints is
            the total number of joint degrees of freedom.

        Notes
        -----
        This function handles:

        - Joint limit enforcement through min/max table lookup when available
        - Multi-DOF joints by processing multiple angles per joint
        - Efficient memory allocation when return_av is pre-allocated

        The function uses CascadedCoords lazy evaluation, so coordinate
        transformations are automatically updated when joint angles change.

        Examples
        --------
        >>> import numpy as np
        >>> from skrobot.models import PR2
        >>> robot = PR2()
        >>> # Get current joint angles
        >>> current_angles = robot.angle_vector()
        >>> # Set new joint angles (with automatic limit enforcement)
        >>> new_angles = np.zeros(len(robot.joint_list))
        >>> robot.angle_vector(new_angles)
        >>> # Efficient repeated calls with pre-allocated array
        >>> result_array = np.zeros(len(robot.joint_list))
        >>> for i in range(100):
        ...     angles = robot.angle_vector(return_av=result_array)
        """
        if return_av is None:
            return_av = np.zeros(_angle_vector_length(self.joint_list),
                                 dtype=np.float32)
        if av is not None:
            av = np.array(av)

        for j, start, stop in _angle_vector_slots(self.joint_list):
            is_vector = stop - start > 1
            if av is not None:
                if not (j.joint_min_max_table is None
                        or j.joint_min_max_target is None):
                    av = self.calc_joint_angle_from_min_max_table(start, j, av)
                elif is_vector:
                    j.joint_angle(av[start:stop])
                else:
                    j.joint_angle(av[start])
            if is_vector:
                return_av[start:stop] = j.joint_angle()
            elif j.joint_dof == 1:
                return_av[start] = j.joint_angle()
        return return_av

    def angle_vector_index(self, joint):
        """Where ``joint``'s value starts in :meth:`angle_vector`.

        Use this, not ``joint_list.index(joint)``, to find a joint in an
        angle vector: the two differ as soon as a planar or floating
        joint, which takes 3 or 6 entries, comes before it.

        Parameters
        ----------
        joint : Joint
            A joint of ``joint_list``.

        Returns
        -------
        index : int
            ``av[index]`` is the joint's value, or the first of its
            ``joint_dof`` values for a multi-DoF joint.

        Raises
        ------
        ValueError
            If ``joint`` is not in ``joint_list``.
        """
        for j, start, _ in _angle_vector_slots(self.joint_list):
            if j is joint:
                return start
        raise ValueError('{} is not in joint_list'.format(joint))

    def forward_kinematics(self, av=None, return_av=None):
        """Compute forward kinematics.

        This function sets joint angles and computes the forward kinematics
        to update the positions and orientations of all links in the robot.

        Parameters
        ----------
        av : numpy.ndarray or None
            Joint angle vector. If None, uses current joint angles.
        return_av : numpy.ndarray or None
            Pre-allocated array to store the result. If None, creates a new array.
            This can improve performance when called repeatedly.

        Returns
        -------
        av : numpy.ndarray
            Current angle vector after forward kinematics computation.

        Notes
        -----
        This is a wrapper function for `angle_vector` that provides a more
        intuitive name for computing forward kinematics. The function:

        1. Sets joint angles if av is provided
        2. Updates the kinematic chain (implicit through joint angle setting)
        3. Returns the current angle vector

        **Important:** After setting joint angles with `joint.joint_angle()`,
        you typically do not need to explicitly call `forward_kinematics()`
        because scikit-robot uses the CascadedCoords class which implements lazy
        evaluation. The coordinate transformations are automatically computed
        when needed (e.g., when accessing `worldpos()` or `worldrot()`).
        Explicit calls to `forward_kinematics()` are only necessary when you
        need to ensure all transformations are computed immediately.

        Examples
        --------
        >>> import numpy as np
        >>> from skrobot.models import PR2
        >>> robot = PR2()
        >>> # Set specific joint angles and compute forward kinematics
        >>> angles = np.zeros(len(robot.joint_list))
        >>> current_av = robot.forward_kinematics(angles)
        >>> # Get current configuration after forward kinematics
        >>> pos = robot.rarm.end_coords.worldpos()
        """
        return self.angle_vector(av, return_av)

    def calc_joint_angle_from_min_max_table(self, index, j, av):
        # currently only 1dof joint is supported
        if j.joint_dof == 1 and \
           j.joint_min_max_target.joint_dof == 1:
            # find index of joint-min-max-target in the angle vector
            jj = j.joint_min_max_target
            starts = [start for joint, start, _
                      in _angle_vector_slots(self.joint_list)
                      if joint is jj]
            if not starts:
                raise ValueError(
                    'joint limit table of {} refers to {}, which is not '
                    'in joint_list'.format(j, jj))
            ii = starts[0]
            tmp_joint_angle = av[index]
            tmp_target_joint_angle = av[ii]
            tmp_joint_min_angle = j.joint_min_max_table_min_angle(
                tmp_target_joint_angle)
            tmp_joint_max_angle = j.joint_min_max_table_max_angle(
                tmp_target_joint_angle)
            tmp_target_joint_min_angle = j.joint_min_max_table_min_angle(
                tmp_joint_angle)
            tmp_target_joint_max_angle = j.joint_min_max_table_max_angle(
                tmp_joint_angle)

            if tmp_joint_min_angle <= tmp_joint_angle and \
               tmp_joint_min_angle <= tmp_joint_max_angle:
                j.joint_angle(tmp_joint_angle)
                jj.joint_angle(tmp_target_joint_angle)
            else:
                i = 0.0
                while i > 1.0:
                    tmp_joint_min_angle = j.joint_min_max_table_min_angle(
                        tmp_target_joint_angle)
                    tmp_joint_max_angle = j.joint_min_max_table_max_angle(
                        tmp_target_joint_angle)
                    tmp_target_joint_min_angle = \
                        j.joint_min_max_table_min_angle(tmp_joint_angle)
                    tmp_target_joint_max_angle = \
                        j.joint_min_max_table_max_angle(tmp_joint_angle)
                    if tmp_joint_angle < tmp_joint_min_angle:
                        tmp_joint_angle += (tmp_joint_min_angle
                                            - tmp_joint_angle) * i
                    if tmp_joint_angle > tmp_joint_max_angle:
                        tmp_joint_angle += (tmp_joint_max_angle
                                            - tmp_joint_angle) * i
                    if tmp_target_joint_angle < tmp_target_joint_min_angle:
                        tmp_target_joint_angle += \
                            (tmp_target_joint_min_angle
                             - tmp_target_joint_angle) * i
                    if tmp_target_joint_angle > tmp_target_joint_max_angle:
                        tmp_target_joint_angle += \
                            (tmp_target_joint_max_angle
                             - tmp_target_joint_angle) * i
                j.joint_angle(tmp_joint_angle)
                jj.joint_angle(tmp_target_joint_angle)
                av[index] = tmp_joint_angle
                av[ii] = tmp_target_joint_angle
        return av

    def apply_joint_limit_table_constraints(self, max_iterations=5):
        """Apply joint limit table constraints iteratively.

        For joints with bidirectional joint limit tables (where joint A's
        limits depend on joint B and vice versa), this method iteratively
        clips joint angles until all constraints are satisfied.

        Parameters
        ----------
        max_iterations : int
            Maximum number of iterations for convergence.

        Returns
        -------
        numpy.ndarray
            The angle vector after applying constraints.
        """
        # Find joints with joint limit tables
        table_joints = []
        for j in self.joint_list:
            if j.joint_min_max_table is not None \
               and j.joint_min_max_target is not None:
                table_joints.append(j)

        if not table_joints:
            return self.angle_vector()

        for _ in range(max_iterations):
            changed = False
            for j in table_joints:
                current_angle = j.joint_angle()
                target_angle = j.joint_min_max_target.joint_angle()

                # Get limits based on target joint's current angle
                min_angle = j.joint_min_max_table.min_angle_function(
                    target_angle)
                max_angle = j.joint_min_max_table.max_angle_function(
                    target_angle)

                # Handle infeasible region (max < min)
                if max_angle < min_angle:
                    # Clip to midpoint of infeasible region
                    midpoint = 0.5 * (min_angle + max_angle)
                    if abs(current_angle - midpoint) > 1e-6:
                        j.joint_angle(midpoint)
                        changed = True
                elif current_angle < min_angle:
                    j.joint_angle(min_angle)
                    changed = True
                elif current_angle > max_angle:
                    j.joint_angle(max_angle)
                    changed = True

            if not changed:
                break

        return self.angle_vector()

    def move_joints(self, union_vel,
                    union_link_list=None,
                    periodic_time=0.05,
                    joint_args=None,
                    move_joints_hook=None,
                    *args, **kwargs):
        if union_link_list is None:
            union_link_list = self.calc_union_link_list(self.link_list)

        dav = self.calc_joint_angle_speed(union_vel, *args, **kwargs)

        tmp_gain = self.calc_joint_angle_speed_gain(
            union_link_list, dav, periodic_time)
        min_gain = 1.0
        for i in range(len(tmp_gain)):
            if tmp_gain[i] < min_gain:
                min_gain = tmp_gain[i]
        dav = min_gain * dav
        i = 0
        link_index = 0
        while link_index < len(union_link_list):
            joint = union_link_list[link_index].joint
            if joint.joint_dof == 1:
                dtheta = dav[i]
            else:
                dtheta = dav[i:i + joint.joint_dof]
            union_link_list[link_index].joint.joint_angle(
                dtheta, relative=True)
            i += joint.joint_dof
            link_index += 1
        if move_joints_hook:
            for hook in move_joints_hook:
                hook()
        return True

    def collision_avoidance_link_pair_from_link_list(self,
                                                     link_list,
                                                     obstacles=None):
        return []

    def move_joints_avoidance(self,
                              union_vel,
                              union_link_list=None,
                              link_list=None,
                              n_joint_dimension=None,
                              weight=None,
                              null_space=None,
                              avoid_nspace_gain=0.01,
                              avoid_weight_gain=1.0,
                              avoid_collision_distance=200,
                              avoid_collision_null_gain=1.0,
                              avoid_collision_joint_gain=1.0,
                              collision_avoidance_link_pair=None,
                              cog_gain=0.0,
                              target_centroid_pos=None,
                              centroid_offset_func=None,
                              cog_translation_axis='z',
                              cog_null_space=False,
                              additional_weight_list=None,
                              additional_nspace_list=None,
                              jacobi=None,
                              obstacles=None,
                              *args, **kwargs):
        additional_weight_list = additional_weight_list or []
        angle_speed_collision_blending = 0.0
        if n_joint_dimension is None:
            n_joint_dimension = self.calc_target_joint_dimension(
                union_link_list)
        if weight is None:
            weight = np.ones(n_joint_dimension, dtype=np.float64)
        if jacobi is None:
            logger.error('jacobi is required')
            return True
        if collision_avoidance_link_pair is None:
            self.collision_avoidance_link_pair_from_link_list(
                link_list,
                obstacles=obstacles)

        weight = self.calc_inverse_kinematics_weight_from_link_list(
            link_list, weight=weight,
            n_joint_dimension=n_joint_dimension,
            avoid_weight_gain=avoid_weight_gain,
            union_link_list=union_link_list,
            additional_weight_list=additional_weight_list
        )

        # calc inverse jacobian and projection jacobian
        j_sharp = self.calc_inverse_jacobian(jacobi,
                                             weight=weight,
                                             *args, **kwargs)

        #
        # angle-speed-collision-avoidance: avoiding self collision
        #
        # qca = J#t a dx + ( I - J# J ) Jt b dx
        #
        # dx = p                     if |p| > d_yz
        #    = (dyz / |p|  - 1) p    else
        #
        # a : avoid-collision-joint-gain
        # b : avoid-collision-null-gain
        #
        # implementation issue:
        # when link and object are collide,
        # p = (nearestpoint_on_object_surface - center_of_link )
        # else
        # p = (nearestpoint_on_object_surface - neareset_point_on_link_surface)
        #
        # H. Sugiura, M. Gienger, H. Janssen, C. Goerick: "Real-Time Self
        # Collision Avoidance for Humanoids by means of Nullspace Criteria
        # and Task Intervals" In Humanoids 2006.
        #
        # H. Sugiura, M. Gienger, H. Janssen and C. Goerick : "Real-Time
        # Collision Avoidance with Whole Body Motion Control for Humanoid
        # Robots", In IROS 2007, 2053--2058
        #

        self.collision_avoidance_null_vector = []
        self.collision_avoidance_joint_vector = []

        angle_speed_collision_avoidance = None
        if collision_avoidance_link_pair is not None \
           and avoid_collision_distance > 0.0 \
           and (avoid_collision_joint_gain > 0.0
                or avoid_collision_null_gain > 0.0):
            angle_speed_collision_avoidance = self.collision_avoidance(
                avoid_collision_distance=avoid_collision_distance,
                avoid_collision_null_gain=avoid_collision_null_gain,
                avoid_collision_joint_gain=avoid_collision_joint_gain,
                weight=weight,
                collision_avoidance_link_pair=collision_avoidance_link_pair,
                *args,
                **kwargs)
            # (setq min-distance
            # (car (elt (send self :get :collision-distance) 0)))
            # (setq angle-speed-collision-blending
            #  (cond ((<= avoid-collision-joint-gain 0.0) 0.0)
            #   ((< min-distance (* 0.1 avoid-collision-distance))
            #    1.0)
            #   ((< min-distance avoid-collision-distance)
            #    (/ (- avoid-collision-distance min-distance)
            #     (* 0.9 avoid-collision-distance)))
            #   (t
            #    0.0)))

        tmp_nspace = self.calc_inverse_kinematics_nspace_from_link_list(
            link_list,
            union_link_list=union_link_list,
            avoid_nspace_gain=avoid_nspace_gain,
            weight=weight,
            n_joint_dimension=n_joint_dimension,
            null_space=null_space,
            additional_nspace_list=additional_nspace_list)

        # if len(self.collision_avoidance_null_vector):
        #     tmp_nspace += self.collision_avoidance_null_vector

        #
        # q = f(d) qca + {1 - f(d)} qwbm
        #
        # f(d) = (d - da) / (db - da), if d < da
        #      = 0                   , otherwise
        # da : avoid-collision-distance
        # db : avoid-collision-distance*0.1
        #
        # H. Sugiura, IROS 2007
        #
        # qwbm = J# x + N W y
        #
        # J# = W Jt(J W Jt + kI)-1 (Weighted SR-Inverse)
        # N  = E - J#J
        #
        # SR-inverse :
        # Y. Nakamura and H. Hanafusa : "Inverse Kinematic Solutions With
        # Singularity Robustness for Robot Manipulator Control"
        # J. Dyn. Sys., Meas., Control  1986. vol 108, Issue 3, pp. 163--172.
        #
        self.move_joints(union_vel,
                         union_link_list=union_link_list,
                         null_space=tmp_nspace,
                         angle_speed=angle_speed_collision_avoidance,
                         angle_speed_blending=angle_speed_collision_blending,
                         weight=weight,
                         jacobi=jacobi,
                         j_sharp=j_sharp,
                         *args, **kwargs)

    def calc_vel_from_pos(self, dif_pos, position_mask=True, p_limit=100.0):
        """Calculate velocity from difference position

        Parameters
        ----------
        dif_pos : np.ndarray
            [m] order
        position_mask : str, bool, list, or numpy.ndarray
            Specifies which position axes to CONSTRAIN
        p_limit : float
            Position limit

        Returns
        -------
        vel_p : np.ndarray
        """
        if LA.norm(dif_pos) > p_limit:
            dif_pos = p_limit * normalize_vector(dif_pos)
        mask_vec = normalize_mask(position_mask)
        return select_by_mask(dif_pos, mask_vec)

    def calc_vel_from_rot(self, dif_rot, rotation_mask=True,
                          r_limit=0.5, rotation_mirror=None):
        """Calculate velocity from difference rotation

        Parameters
        ----------
        dif_rot : np.ndarray
            Rotation difference
        rotation_mask : str, bool, list, or numpy.ndarray
            Specifies which rotation axes to CONSTRAIN
        r_limit : float
            Rotation limit
        rotation_mirror : str or None
            Mirror axis

        Returns
        -------
        vel_r : np.ndarray
        """
        if LA.norm(dif_rot) > r_limit:
            dif_rot = r_limit * normalize_vector(dif_rot)
        mask_vec = normalize_mask(rotation_mask)
        return select_by_mask(dif_rot, mask_vec, rotation_mirror)

    def calc_nspace_from_joint_limit(self,
                                     avoid_nspace_gain,
                                     union_link_list,
                                     weight):
        """Calculate null-space according to joint limit."""
        if avoid_nspace_gain > 0.0:
            joint_list = [ul.joint for ul in union_link_list]
            nspace = avoid_nspace_gain * weight * \
                joint_angle_limit_nspace(joint_list)
        else:
            raise ValueError('avoid_nspace_gain should be greater than '
                             '0.0, given {}'.format(avoid_nspace_gain))
        return nspace

    def calc_inverse_kinematics_nspace_from_link_list(
            self,
            link_list,
            avoid_nspace_gain=0.01,
            union_link_list=None,
            n_joint_dimension=None,
            null_space=None,
            additional_nspace_list=None,
            weight=None):
        additional_nspace_list = additional_nspace_list or []
        if union_link_list is None:
            union_link_list = self.calc_union_link_list(link_list)
        if n_joint_dimension is None:
            n_joint_dimension = self.calc_target_joint_dimension(
                union_link_list)
        if weight is None:
            weight = np.ones(n_joint_dimension, dtype=np.float64)
        # calc null-space from joint-limit
        nspace = self.calc_nspace_from_joint_limit(
            avoid_nspace_gain, union_link_list, weight)

        # add null-space from arguments
        # TODO(support additional_nspace_list)

        if callable(null_space):
            null_space = null_space()
        if null_space is not None:
            nspace = null_space + nspace
        return nspace

    def find_joint_angle_limit_weight_from_union_link_list(
            self, union_link_list):
        names = tuple(set([link.name for link in union_link_list]))
        if names in self.joint_angle_limit_weight_maps:
            return self.joint_angle_limit_weight_maps[names]
        else:
            return (names, False)

    def reset_joint_angle_limit_weight(self, union_link_list):
        names, weights = \
            self.find_joint_angle_limit_weight_from_union_link_list(
                union_link_list)
        if weights is not False:
            self.joint_angle_limit_weight_maps[names] = (names, False)

    def calc_weight_from_joint_limit(
            self,
            avoid_weight_gain,
            link_list,
            union_link_list,
            weight,
            n_joint_dimension=None):
        """Calculate weight according to joint limit."""
        if n_joint_dimension is None:
            n_joint_dimension = self.calc_target_joint_dimension(
                union_link_list)

        link_names, previous_joint_angle_limit_weight = \
            self.find_joint_angle_limit_weight_from_union_link_list(
                union_link_list)
        if previous_joint_angle_limit_weight is False:
            previous_joint_angle_limit_weight = np.inf * \
                np.ones(n_joint_dimension, 'f')
            self.joint_angle_limit_weight_maps[link_names] = (
                link_names, previous_joint_angle_limit_weight)

        new_weight = np.zeros_like(weight, 'f')
        joint_list = [l.joint for l in union_link_list
                      if l.joint is not None]
        if avoid_weight_gain > 0.0:
            current_joint_angle_limit_weight = avoid_weight_gain * \
                joint_angle_limit_weight(joint_list)
            # ``math.isinf`` on plain floats is cheaper than the
            # ufunc dispatch ``np.isinf`` takes on a scalar.
            for i in range(n_joint_dimension):
                curr_w = float(current_joint_angle_limit_weight[i])
                prev_w = float(previous_joint_angle_limit_weight[i])
                if math.isinf(curr_w):
                    # current is inf (with or without prev inf):
                    # both branches assigned 0.0 in the old code.
                    new_weight[i] = 0.0
                elif (curr_w - prev_w) >= 0.0:
                    new_weight[i] = 1.0 / (1.0 + curr_w)
                else:
                    new_weight[i] = 1.0
                previous_joint_angle_limit_weight[i] = curr_w
        elif avoid_weight_gain == 0.0:
            for i in range(n_joint_dimension):
                new_weight[i] = weight[i]

        # ``link_list`` is always wrapped in a list by callers.  For
        # the single-EE case (``len(link_list) == 1``) no joint can
        # be duplicated across chains, so the per-joint n_duplicate
        # computation collapses to 1 and there is nothing to divide.
        # Skip the whole loop in that case.  For multi-EE, precompute
        # the per-joint duplicate count once rather than rescanning
        # ``link_list`` inside the per-joint loop (the inner
        # ``sum([1 for x in link_list if ul in x])`` was O(N * M)
        # over joints and chains, rerun every IK iteration).
        if len(link_list) > 1:
            n_dup_per_ul = [
                sum(1 for x in link_list if ul in x)
                for ul in union_link_list]
            w_cnt = 0
            for idx, ul in enumerate(union_link_list):
                dof = ul.joint.joint_dof
                n_duplicate = n_dup_per_ul[idx]
                if n_duplicate > 1:
                    for i in range(dof):
                        new_weight[w_cnt + i] = \
                            new_weight[w_cnt + i] / n_duplicate
                w_cnt += dof
        return new_weight

    def calc_inverse_kinematics_weight_from_link_list(
            self,
            link_list,
            avoid_weight_gain=1.0,
            union_link_list=None,
            n_joint_dimension=None,
            weight=None,
            additional_weight_list=[]):
        """Calculate all weight from link list."""
        if not (isinstance(link_list[0], tuple)
                or isinstance(link_list[0], list)):
            link_list = [link_list]
        if union_link_list is None:
            union_link_list = self.calc_union_link_list(link_list)
        if n_joint_dimension is None:
            n_joint_dimension = self.calc_target_joint_dimension(
                union_link_list)
        if weight is None:
            weight = np.ones(n_joint_dimension, 'f')

        for link, additional_weight in additional_weight_list:
            if link in union_link_list:
                link_index = union_link_list.index(link)
                index = calc_target_joint_dimension_from_link_list(
                    union_link_list[0:link_index])
                if callable(additional_weight):
                    w = additional_weight()
                else:
                    w = additional_weight
                if link.joint.joint_dof > 1:
                    for joint_dof_index in range(link.joint.joint_dof):
                        weight[index + joint_dof_index] *= w[joint_dof_index]
                else:
                    weight[index] *= w

        tmp_weight = self.calc_weight_from_joint_limit(
            avoid_weight_gain,
            link_list,
            union_link_list,
            weight,
            n_joint_dimension=n_joint_dimension)
        for i in range(n_joint_dimension):
            tmp_weight[i] = weight[i] * tmp_weight[i]
        return tmp_weight

    def inverse_kinematics_loop(
            self,
            dif_pos, dif_rot,
            stop=1,
            loop=0,
            link_list=None,
            move_target=None,
            position_mask=None,
            rotation_mask=None,
            rotation_mirror=None,
            thre=None,
            rthre=None,
            dif_pos_ratio=1.0,
            dif_rot_ratio=1.0,
            union_link_list=None,
            target_coords=None,
            jacobi=None,
            additional_check=None,
            additional_jacobi=None,
            additional_vel=None,
            centroid_thre=1.0,
            target_centroid_pos=None,
            centroid_offset_func=None,
            cog_translation_axis='z',
            cog_null_space=None,
            cog_gain=1.0,
            min_loop=None,
            inverse_kinematics_hook=None,
            joint_list=None,
            **kwargs):
        """inverse-kinematics-loop is one loop calculation.

        In this method, joint position difference satisfying workspace
        difference (dif_pos, dif_rot) are calculated and joint angles
        are updated.
        """
        inverse_kinematics_hook = inverse_kinematics_hook or []

        # Resolve joint_list (alternative to link_list) into a link_list.
        link_list = self._resolve_link_list_arg(link_list, joint_list)

        # Auto-inject visualization hooks from context
        if auto_ik_hook is not None:
            context_hooks = auto_ik_hook()
            if context_hooks:
                inverse_kinematics_hook = list(inverse_kinematics_hook) + context_hooks
        if move_target is None:
            raise NotImplementedError
        move_target = listify(move_target)

        n = len(move_target)

        # Resolve new/legacy mask parameters only if legacy params are used
        # or if masks haven't been resolved yet.  ``_is_resolved_mask_list``
        # is the module-level helper so we don't redefine it on every
        # iteration.
        if not _is_resolved_mask_list(position_mask):
            position_mask, rotation_mask, rotation_mirror = self._resolve_mask_params(
                position_mask, rotation_mask, rotation_mirror)
            position_mask = listify(position_mask, n)
            rotation_mask = listify(rotation_mask, n)
        if thre is None:
            thre = listify(0.001, n)
        if rthre is None:
            rthre = listify(np.deg2rad(1), n)
        if min_loop is None:
            min_loop = stop // 10

        # (if target-centroid-pos (send self :update-mass-properties))
        # ;; dif-pos, dif-rot, move-target,
        # rotation-axis, translation-axis, link-list
        # ;; -> both list and atom OK.
        union_vel = []
        union_vels = []
        vec_count = 0
        success = True
        p_limit = kwargs.pop('p_limit', None)
        r_limit = kwargs.pop('r_limit', None)
        if union_link_list is None:
            union_link_list = self.calc_union_link_list(link_list)
            # reset joint angle limit weight
            if len(union_link_list) != len(link_list):
                self.reset_joint_angle_limit_weight(union_link_list)
        if link_list is None or not isinstance(link_list[0], list):
            link_list = [link_list]
        move_target = listify(move_target)
        link_list = self._reorder_link_lists_for_move_targets(
            link_list, move_target)
        target_coords = listify(target_coords)
        dif_pos = listify(dif_pos)
        dif_rot = listify(dif_rot)
        thre = listify(thre)
        rthre = listify(rthre)

        # argument check
        if not (len(position_mask)
                == len(rotation_mask)
                == len(move_target)
                == len(link_list)
                == len(dif_pos)
                == len(dif_rot)):
            logger.error(
                'list length differ : position_mask %s rotation_mask %s '
                'move-target %s link-list %s dif-pos %s dif-rot %s',
                len(position_mask), len(rotation_mask), len(move_target),
                len(link_list), len(dif_pos), len(dif_rot))
            return 'ik-continuous'

        for i in range(len(rotation_mask)):
            union_vels.append(np.zeros(self.calc_target_axis_dimension(
                rotation_mask[i], position_mask[i],
                rotation_mirror=rotation_mirror), 'f'))

        tmp_additional_jacobi = map(
            lambda aj: aj(link_list) if callable(aj) else aj,
            additional_jacobi)
        # Normalize cog_translation_axis once so the dimension count
        # and the Jacobian / velocity helpers all use the same array.
        cog_axis_mask_arr = normalize_mask(cog_translation_axis)
        if (not cog_null_space) and target_centroid_pos is not None:
            additional_jacobi_dimension = self.calc_target_axis_dimension(
                np.array([0, 0, 0]), cog_axis_mask_arr)
        else:
            additional_jacobi_dimension = 0
        additional_jacobi_dimension += sum(map(lambda aj: (
            aj(link_list) if callable(aj) else aj).shape[0],
            tmp_additional_jacobi))

        # ``inverse_kinematics_args`` already computes the full
        # Jacobian row dimension and forwards it to us as
        # ``kwargs['dim']``; prefer that over recomputing via another
        # ``calc_target_axis_dimension`` call per IK iteration.  The
        # fallback stays for direct callers that bypass
        # ``inverse_kinematics_args``.
        cached_dim = kwargs.get('dim')
        if cached_dim is not None:
            union_vel = np.zeros(cached_dim, 'f')
        else:
            union_vel = np.zeros(self.calc_target_axis_dimension(
                rotation_mask, position_mask,
                rotation_mirror=rotation_mirror)
                + additional_jacobi_dimension, 'f')

        # (if (memq :tmp-dims ik-args)
        #     (setq tmp-dims (cadr (memq :tmp-dims ik-args)))
        #   (progn
        #     (dotimes (i (length rotation-axis))
        #       (push (instantiate float-vector
        # (send self :calc-target-axis-dimension
        # (elt rotation-axis i) (elt translation-axis i))) tmp-dims))
        #     (setq tmp-dims (nreverse tmp-dims))))
        # (if (memq :tmp-dim ik-args)
        #     (setq tmp-dim (cadr (memq :tmp-dim ik-args)))
        #   (setq tmp-dim (instantiate float-vector
        # (send self
        # :calc-target-axis-dimension rotation-axis translation-axis))))

        if callable(jacobi):
            jacobi = jacobi(
                link_list,
                move_target,
                position_mask,
                rotation_mask)
        if jacobi is None:
            jacobi = self.calc_jacobian_from_link_list(
                move_target=move_target,
                link_list=link_list,
                position_mask=position_mask,
                rotation_mask=rotation_mask,
                additional_jacobi_dimension=additional_jacobi_dimension,
            )

        # convergence check
        if min_loop is not None:
            success = loop >= min_loop

        if success is True:
            success = self.ik_convergence_check(dif_pos, dif_rot, thre, rthre)
        if (success and target_centroid_pos is not None
                and not cog_null_space):
            # Treat the CoG as just another converging task: the loop
            # is only "done" when the CoG error is also under
            # ``centroid_thre``. Without this, EE-only convergence
            # short-circuits the iteration (returns 'ik-succeed') and
            # the CoG augmentation we added below never gets a chance
            # to drive the joints.
            cur_cog_xyz = self.update_mass_properties()['total_centroid']
            cog_sel = np.where(np.asarray(cog_axis_mask_arr) == 1)[0]
            cog_err_norm = float(np.linalg.norm(
                (np.asarray(target_centroid_pos)
                 - cur_cog_xyz)[cog_sel]))
            if cog_err_norm > centroid_thre:
                success = False
        if additional_check is not None:
            success &= additional_check()

        # calculation of move-coords velocities from vel-p and vel-r
        for i in range(len(move_target)):
            tmp_union_vel = union_vels[i]
            if p_limit is not None:
                vel_p = self.calc_vel_from_pos(
                    dif_pos[i], position_mask=position_mask[i], p_limit=p_limit)
            else:
                vel_p = self.calc_vel_from_pos(
                    dif_pos[i], position_mask=position_mask[i])
            if r_limit is not None:
                vel_r = self.calc_vel_from_rot(
                    dif_rot[i], rotation_mask=rotation_mask[i],
                    r_limit=r_limit, rotation_mirror=rotation_mirror)
            else:
                vel_r = self.calc_vel_from_rot(
                    dif_rot[i], rotation_mask=rotation_mask[i],
                    rotation_mirror=rotation_mirror)
            for j in range(len(vel_p)):
                tmp_union_vel[j] = dif_pos_ratio * vel_p[j]
            for j in range(len(vel_r)):
                tmp_union_vel[j + len(vel_p)] = dif_rot_ratio * vel_r[j]
            # (when (send self :get :ik-target-error)
            #   (push (list vel-p vel-r) (cdr (assoc (read-from-string (format

        vec_count = 0
        for i in range(len(union_vels)):
            for j in range(len(union_vels[i])):
                union_vel[j + vec_count] = union_vels[i][j]
            vec_count += len(union_vels[i])

        # CoG task: when ``target_centroid_pos`` is set, prepend the
        # CoG Jacobian row(s) and velocity to ``additional_jacobi`` /
        # ``additional_vel`` so the augmented system steers the robot
        # centre of gravity along the axes selected by
        # ``cog_translation_axis``.
        if (not cog_null_space) and target_centroid_pos is not None:
            cog_gain_clipped = (
                cog_gain if cog_gain <= 1.0 else 1.0)
            # One mass-properties refresh shared between the Jacobian
            # and velocity helpers. ``calc_vel_for_cog`` reads from
            # ``self._cached_mass_props`` when given
            # ``update_mass_properties=False``.
            mp = self.update_mass_properties()
            self._cached_mass_props = mp
            cog_jac = self.calc_cog_jacobian_from_link_list(
                link_list=union_link_list,
                translation_axis=cog_axis_mask_arr,
                update_mass_properties=False,
                n_joint_dimension=jacobi.shape[1],
            )
            cog_vel = self.calc_vel_for_cog(
                target_centroid_pos,
                translation_axis=cog_axis_mask_arr,
                cog_gain=cog_gain_clipped,
                update_mass_properties=False,
                centroid_offset_func=centroid_offset_func,
            )
            additional_jacobi = [cog_jac] + list(additional_jacobi or [])
            additional_vel = [cog_vel] + list(additional_vel or [])

        # append additional-jacobi and additional-vel
        if additional_jacobi is not None:
            additional_velocity_list = list(
                map(lambda x:
                    x(link_list) if callable(x) else x,
                    additional_vel))
            row0 = len(union_vel) - sum(map(len, additional_velocity_list))
            for i_add_jacobi in range(len(additional_jacobi)):
                add_jacobi = additional_jacobi[i_add_jacobi]
                if callable(add_jacobi):
                    add_jacobi = add_jacobi(link_list)
                add_vel = additional_velocity_list[i_add_jacobi]
                for i_row in range(add_jacobi.shape[0]):
                    # set additional-jacobi
                    for i_col in range(add_jacobi.shape[1]):
                        jacobi[row0 + i_row][i_col] = add_jacobi[i_row][i_col]
                    union_vel[row0 + i_row] = add_vel[i_row]
                row0 += len(add_vel)

        # check loop end
        if success:
            return 'ik-succeed'

        for hook in inverse_kinematics_hook:
            hook()
        self.collision_pair_list = None
        self.move_joints_avoidance(
            union_vel,
            union_link_list=union_link_list,
            link_list=link_list,
            position_mask=position_mask,
            rotation_mask=rotation_mask,
            jacobi=jacobi,
            **kwargs)
        return 'ik-continuous'

    def inverse_kinematics_args(
            self,
            union_link_list=None,
            position_mask=None,
            rotation_mask=None,
            rotation_mirror=None,
            additional_jacobi_dimension=0,
            **kwargs):
        if union_link_list is None:
            union_link_list = []

        if position_mask is None:
            position_mask = []
        if rotation_mask is None:
            rotation_mask = []
        c = self.calc_target_joint_dimension(
            union_link_list)
        # add dimensions of additional-jacobi
        r = self.calc_target_axis_dimension(
            rotation_mask, position_mask,
            rotation_mirror=rotation_mirror) + additional_jacobi_dimension

        jacobian = make_matrix(r, c)
        ret = make_matrix(c, r)

        union_vels = []
        for pmask, rmask in zip(position_mask, rotation_mask):
            union_vels.append(np.zeros(
                self.calc_target_axis_dimension(rmask, pmask,
                                                rotation_mirror=rotation_mirror), 'f'))
        return dict(dim=r,
                    jacobian=jacobian,
                    n_joint_dimension=c,
                    ret=ret,
                    **kwargs)

    def _find_fullbody_root_link(self):
        root_link = getattr(self, 'root_link', None)
        if root_link is not None:
            return root_link
        for link in self.link_list:
            if link.parent_link is None:
                return link
        raise RuntimeError(
            'Cannot determine root_link for fullbody IK; '
            'set self.root_link or ensure one link has no parent_link.')

    def _attach_virtual_base_joint(self, use_base, link_list):
        """Inject a temporary virtual joint above root_link so IK can
        solve for the base pose as additional DoFs.

        Returns a state dict used by _detach_virtual_base_joint to
        undo the injection, and the rewritten link_list that contains
        root_link at the head of every sub-chain.
        """
        if use_base == 'planar':
            joint_cls = PlanarJoint
        elif use_base == '6dof':
            joint_cls = FloatingJoint
        else:
            raise ValueError(
                "use_base must be False, 'planar', or '6dof', got %r"
                % (use_base,))
        root_link = self._find_fullbody_root_link()
        virtual_link = Link(name='_fullbody_ik_virtual_world')
        # The virtual joint moves root_link relative to root_link's
        # coordinate parent (usually the robot model), so the joint's
        # frame is that parent's world frame. Left at the world origin,
        # the Jacobian's base columns ignore the robot's own pose: once
        # the robot is turned, x/y/yaw point the wrong way and the solve
        # diverges.
        if root_link.parent is not None:
            virtual_link.newcoords(root_link.parent.copy_worldcoords())
        state = {
            'root_link': root_link,
            'virtual_link': virtual_link,
            'orig_parent_link': root_link._parent_link,
            'orig_joint': root_link.joint,
            'rel_entries': [],
            # root_link's own coords, relative to its coordinate parent
            'orig_local': Coordinates(pos=root_link.translation.copy(),
                                      rot=root_link.rotation.copy()),
        }
        virtual_joint = joint_cls(
            parent_link=virtual_link,
            child_link=root_link,
            name='_fullbody_ik_base_joint',
        )
        # joint_angle writes default_coords (+ the joint's motion) into
        # root_link's local coords, but Joint.__init__ took them from
        # copy_coords(), which is the world pose: away from the origin,
        # the first step would move root_link by the robot's own pose.
        virtual_joint.default_coords = Coordinates(
            pos=root_link.translation.copy(),
            rot=root_link.rotation.copy())
        # Detach root_link from its original parent's _child_links before
        # reparenting so the kinematic graph stays consistent (a link must
        # appear in at most one parent's child list at a time).
        state['orig_parent_had_child'] = False
        if state['orig_parent_link'] is not None and root_link in \
                state['orig_parent_link']._child_links:
            state['orig_parent_link'].del_child_link(root_link)
            state['orig_parent_had_child'] = True
        root_link._parent_link = virtual_link
        virtual_link.add_child_link(root_link)
        root_link.joint = virtual_joint
        state['virtual_joint'] = virtual_joint
        # Make _is_relevant(virtual_joint, link) return True for every link
        # in the robot (the virtual joint sits at the root so it influences
        # every descendant).
        if self._relevance_predicate_table is not None:
            for link in self.link_list:
                key = (virtual_joint, link)
                self._relevance_predicate_table[key] = True
                state['rel_entries'].append(key)
        # Prepend root_link to every sub link_list so the virtual joint
        # enters union_link_list and contributes Jacobian columns.
        if link_list is None:
            new_link_list = None
        else:
            if len(link_list) > 0 and not isinstance(link_list[0], list):
                sub_lists = [list(link_list)]
            else:
                sub_lists = [list(ll) for ll in link_list]
            new_link_list = [
                [root_link] + [lk for lk in ll if lk is not root_link]
                for ll in sub_lists
            ]
        state['link_list'] = new_link_list
        return state

    def _detach_virtual_base_joint(self, state):
        root_link = state['root_link']
        virtual_link = state['virtual_link']
        root_link.joint = state['orig_joint']
        root_link._parent_link = state['orig_parent_link']
        if root_link in virtual_link._child_links:
            virtual_link.del_child_link(root_link)
        # Restore the original parent -> root_link child edge we removed
        # during attach, if it existed before.
        if state.get('orig_parent_had_child') \
                and state['orig_parent_link'] is not None:
            state['orig_parent_link'].add_child_link(root_link)
        if self._relevance_predicate_table is not None:
            for key in state['rel_entries']:
                self._relevance_predicate_table.pop(key, None)
        # The solve left the base pose in root_link's local coords, i.e.
        # root_link is now offset from the robot. Move that pose onto the
        # robot and put root_link back where it was in it, so the robot's
        # coords are its base pose (as batch IK's base_poses are) and a
        # later robot.newcoords() does not carry the offset along.
        if root_link.parent is self:
            root_world = root_link.copy_worldcoords()
            root_link.newcoords(state['orig_local'].copy_worldcoords())
            self.newcoords(
                root_world.transform(
                    state['orig_local'].inverse_transformation()),
                relative_coords='world')

    def _attach_batch_virtual_base_chain(self, use_base, link_list):
        """Inject a chain of single-DoF virtual joints above ``root_link``.

        Unlike :meth:`_attach_virtual_base_joint`, which uses the multi-DoF
        :class:`PlanarJoint` / :class:`FloatingJoint`, the batch IK solver
        only supports single-DoF joints. We decompose the virtual base into
        an equivalent chain of :class:`LinearJoint` and
        :class:`RotationalJoint` links so ``extract_fk_parameters`` and
        ``compute_geometric_jacobian_batched_*`` accept it unchanged.

        Chain layouts:

        - ``'planar'``: ``world -> px -> py -> rz -> root`` (3 DoF).
        - ``'6dof'``:   ``world -> px -> py -> pz -> rx -> ry -> rz ->
          root`` (6 DoF, body-fixed XYZ-Euler).

        The chain is kinematically equivalent to the corresponding
        multi-DoF :class:`PlanarJoint` / :class:`FloatingJoint` because
        subsequent joints in a serial chain operate in the preceding
        joint's body frame, which reproduces intrinsic-Euler composition.
        """
        if use_base == 'planar':
            specs = [
                ('lin', 'x'),
                ('lin', 'y'),
                ('rot', 'z'),
            ]
            n_dof = 3
        elif use_base == '6dof':
            specs = [
                ('lin', 'x'),
                ('lin', 'y'),
                ('lin', 'z'),
                ('rot', 'x'),
                ('rot', 'y'),
                ('rot', 'z'),
            ]
            n_dof = 6
        else:
            raise ValueError(
                "use_base must be False, 'planar', or '6dof', got %r"
                % (use_base,))

        root_link = self._find_fullbody_root_link()
        # The chain starts where root_link stands, so its DoFs move the
        # base in the base's own frame (as PlanarJoint / FloatingJoint do
        # with their default_coords). At the world origin they would turn
        # the robot about the origin, and the angles would mean nothing
        # without the start pose.
        root0 = root_link.copy_worldcoords()
        virtual_world = Link(name='_batch_ik_virtual_world')
        virtual_world.newcoords(root0.copy_worldcoords())

        chain_links = []
        chain_joints = []
        parent = virtual_world
        for i, (kind, axis) in enumerate(specs):
            # The final joint in the chain attaches to the real root_link.
            if i == len(specs) - 1:
                child = root_link
            else:
                child = Link(name='_batch_ik_virtual_{}_{}'.format(
                    i, axis))
                child.newcoords(root0.copy_worldcoords())
                chain_links.append(child)
            if kind == 'lin':
                j = LinearJoint(
                    axis=axis,
                    parent_link=parent, child_link=child,
                    name='_batch_ik_virtual_{}{}_joint'.format(kind, axis),
                    min_angle=-np.inf, max_angle=np.inf,
                    max_joint_velocity=np.inf,
                )
            else:
                j = RotationalJoint(
                    axis=axis,
                    parent_link=parent, child_link=child,
                    name='_batch_ik_virtual_{}{}_joint'.format(kind, axis),
                    min_angle=-np.inf, max_angle=np.inf,
                    max_joint_velocity=np.inf,
                )
            chain_joints.append(j)
            parent.add_child_link(child)
            # Wire child -> its joint + parent link (Joint.__init__ records
            # parent_link/child_link but does not mutate the child's
            # .joint or ._parent_link fields).
            if child is not root_link:
                child.joint = j
                child._parent_link = parent
            parent = child

        # The final chain link IS root_link. Its original parent/joint are
        # snapshotted so we can restore them in detach.
        state = {
            'root_link': root_link,
            'virtual_world': virtual_world,
            'chain_links': chain_links,
            'chain_joints': chain_joints,
            'n_dof': n_dof,
            'use_base': use_base,
            'orig_parent_link': root_link._parent_link,
            'orig_joint': root_link.joint,
            'orig_parent_had_child': False,
            # The chain's angles move root_link from root0, in its own
            # frame; keep root0 (and root_link in the robot's frame) so
            # base_poses can be returned as the robot's world pose.
            'base_frame': (root0,
                           self.copy_worldcoords().inverse_transformation()
                           .transform(root0)),
        }
        # Detach root_link from its original parent's child list before
        # reparenting so the graph stays consistent (a link must appear in
        # at most one parent's child list at a time).
        if state['orig_parent_link'] is not None and root_link in \
                state['orig_parent_link']._child_links:
            state['orig_parent_link'].del_child_link(root_link)
            state['orig_parent_had_child'] = True
        root_link._parent_link = chain_joints[-1].parent_link
        root_link.joint = chain_joints[-1]

        # Prepend the full virtual chain (in kinematic order, excluding
        # virtual_world which has no joint) to every sub link_list, so the
        # batch solver's union_link_list sees the virtual joints.
        virtual_chain_links = chain_links + [root_link]
        if link_list is None:
            new_link_list = None
        else:
            was_nested = (
                len(link_list) > 0 and isinstance(link_list[0], list))
            if was_nested:
                sub_lists = [list(ll) for ll in link_list]
            else:
                sub_lists = [list(link_list)]
            rewritten = [
                list(virtual_chain_links)
                + [lk for lk in ll if lk is not root_link]
                for ll in sub_lists
            ]
            new_link_list = rewritten if was_nested else rewritten[0]
        state['link_list'] = new_link_list
        state['virtual_chain_links'] = virtual_chain_links
        state['was_nested'] = was_nested if link_list is not None else False
        return state

    def _detach_batch_virtual_base_chain(self, state):
        """Undo a previous ``_attach_batch_virtual_base_chain`` call."""
        root_link = state['root_link']
        root_link._parent_link = state['orig_parent_link']
        root_link.joint = state['orig_joint']
        # Break parent/child links within the virtual chain so GC can
        # reclaim them; joints hold strong refs both ways.
        for j in state['chain_joints']:
            pl = j.parent_link
            cl = j.child_link
            if cl in pl._child_links:
                pl.del_child_link(cl)
        # Restore the original parent -> root_link edge we removed in
        # attach, if one existed. Placed after chain-teardown so root_link
        # is only re-added once its virtual-chain parent edge is gone.
        if state.get('orig_parent_had_child') \
                and state['orig_parent_link'] is not None:
            state['orig_parent_link'].add_child_link(root_link)

    def inverse_kinematics(
            self,
            target_coords,
            stop=50,
            link_list=None,
            move_target=None,
            revert_if_fail=True,
            position_mask=None,
            rotation_mask=None,
            rotation_mirror=None,
            joint_args=None,
            thre=None,
            rthre=None,
            union_link_list=None,
            centroid_thre=1.0,
            target_centroid_pos=None,
            centroid_offset_func=None,
            cog_translation_axis='z',
            cog_null_space=False,
            periodic_time=0.5,
            check_collision=None,
            additional_jacobi=None,
            additional_vel=None,
            translation_tolerance=None,
            rotation_tolerance=None,
            use_base=False,
            base_weight=None,
            joint_list=None,
            invariant_joint_list=None,
            warn_if_fail=True,
            **kwargs):
        """Solve inverse kinematics to reach target coordinates.

        The solve starts from the model's current joint angles, so the
        current posture is effectively part of the input: it can determine
        whether the solve converges and which IK branch is selected. When a
        solve fails, or when you want a repeatable branch, set the model to a
        known reference posture (for example, ``reset_pose``) before calling
        this method. For automatic retries from perturbed seeds, use
        :meth:`batch_inverse_kinematics`.

        Parameters
        ----------
        target_coords : skrobot.coordinates.Coordinates or list
            Target coordinate(s) for the end-effector(s).
        stop : int
            Maximum number of iterations.
        move_target : skrobot.coordinates.Coordinates or list
            End-effector coordinate frame(s).
        joint_list : list[skrobot.model.Joint] or list[list] or None
            (Recommended) Joints to actuate -- the most direct way to
            express "which joints move", and the preferred spelling.  May be
            flat (single chain) or nested (one list per end-effector).  When
            neither ``joint_list`` nor ``link_list`` is given, the chain is
            inferred from ``move_target``.  Mutually exclusive with
            ``link_list`` (passing both raises ``ValueError``).
        link_list : list or None
            (Legacy) Equivalent to ``joint_list`` but expressed as links;
            each link's ``link.joint`` is actuated.  ``link_list`` was the
            original spelling and is kept for backward compatibility, but
            ``joint_list`` reads more directly since IK acts on joints.
            Mutually exclusive with ``joint_list``.
        invariant_joint_list : list[skrobot.model.Joint] or None
            Joints to hold fixed during the solve.  The actuated joints
            become the resolved chain minus these, so you can e.g. solve the
            default arm chain while keeping a specific joint locked.  Raises
            ``ValueError`` if it would remove every actuated joint.
        revert_if_fail : bool
            If True (default), a failed solve puts the joint angles back to
            where they were before the call and returns False.  If False,
            the joint angles are left at the last iterate and that angle
            vector is returned even though the target was not reached.
        warn_if_fail : bool
            If True (default), a failed solve logs a warning naming each
            unreached ``move_target`` with its remaining position [m] and
            rotation [deg] error.  Set False when failure is expected and
            handled by the caller (e.g. retrying from other seeds).
        position_mask : str, bool, list, numpy.ndarray, or None
            Specifies which position axes to CONSTRAIN.
            - True: constrain all axes (default)
            - False/None: no constraint
            - 'z': constrain z-axis only
            - 'xy': constrain x,y axes
            - [1, 1, 0]: direct specification (constrain x,y)
        rotation_mask : str, bool, list, numpy.ndarray, or None
            Specifies which rotation axes to CONSTRAIN.
            Same format as position_mask.
        rotation_mirror : str or None
            Mirror axis ('x', 'y', 'z') for allowing
            180-degree rotations around the specified axis.
        translation_tolerance : list or None
            Per-axis position tolerance from target as [x_tol, y_tol, z_tol]
            in meters. If error on an axis is within tolerance, it's treated
            as reached. Use None for no tolerance on an axis.
        rotation_tolerance : list or None
            Per-axis rotation tolerance from target as
            [roll_tol, pitch_tol, yaw_tol] in radians. If error on an axis
            is within tolerance, it's treated as reached.
        use_base : False, 'planar', or '6dof'
            If not False, inject a virtual joint above root_link so
            fullbody inverse kinematics can solve for the base pose as
            additional DoFs. 'planar' uses 3 DoF (x, y, yaw), intended
            for flat-ground mobile bases. '6dof' uses 6 DoF
            (x, y, z, rx, ry, rz), appropriate for humanoids on uneven
            terrain when combined with held-fixed end-effectors (feet)
            as contact constraints. The virtual joint is detached
            before the call returns.
        base_weight : float, sequence, or None
            Per-DoF weighting of the virtual base joint in the weighted
            SR-inverse. Only meaningful when ``use_base`` is set.
            ``1.0`` (default when ``use_base`` is set) treats base DoFs
            the same as arm joints. Values ``< 1.0`` make the base
            "heavier" and prefer arm motion; values ``> 1.0`` make the
            base "lighter" and prefer base motion. A sequence of length
            matching the base joint's DoF (3 for ``'planar'``, 6 for
            ``'6dof'``) allows per-axis weighting, e.g. ``[1.0, 1.0,
            0.1]`` for planar to discourage yaw changes.
        **kwargs
            Additional keyword arguments passed to inverse_kinematics_loop.

        Returns
        -------
        numpy.ndarray or False
            Joint angle vector if successful.  On failure (e.g. the target
            is out of reach), False with ``revert_if_fail=True`` (the
            default), or the last iterate's angle vector with
            ``revert_if_fail=False``.

        See Also
        --------
        batch_inverse_kinematics : Solve many poses, optionally retrying each
            from perturbed initial seeds.
        """
        # Handle legacy parameters for backwards compatibility
        if 'translation_axis' in kwargs:
            if position_mask is None:
                position_mask, _ = convert_legacy_axis_to_mask(
                    kwargs.pop('translation_axis'))
            else:
                kwargs.pop('translation_axis')
        if 'rotation_axis' in kwargs:
            if rotation_mask is None:
                rotation_mask, mirror = convert_legacy_axis_to_mask(
                    kwargs.pop('rotation_axis'))
                if mirror is not None and rotation_mirror is None:
                    rotation_mirror = mirror
            else:
                kwargs.pop('rotation_axis')

        # Resolve mask parameters
        position_mask, rotation_mask, rotation_mirror = self._resolve_mask_params(
            position_mask, rotation_mask, rotation_mirror)

        # Resolve joint_list (an alternative spelling of link_list that names
        # the actuated joints directly) into a link_list.
        link_list = self._resolve_link_list_arg(link_list, joint_list)

        # Hold invariant joints fixed by removing them from the actuated set.
        link_list = self._apply_invariant_joint_list(
            link_list, invariant_joint_list)

        # Reject a non-default but empty actuated set with a clear error,
        # rather than letting it surface as a downstream IndexError.  A
        # ``None`` link_list means "infer the default chain", so it is left
        # alone; ``use_base`` adds base DoFs, so an otherwise-empty set is
        # still solvable in that case.
        if (link_list is not None and not use_base
                and self._actuated_dof(link_list) == 0):
            raise ValueError(
                'inverse_kinematics has no actuated joints to solve: the '
                'joint_list/link_list is empty or every joint was made '
                'invariant.')

        # Inject virtual joint for fullbody IK if requested.
        _base_state = None
        if use_base:
            _base_state = self._attach_virtual_base_joint(use_base, link_list)
            link_list = _base_state['link_list']
            base_joint_dof = _base_state['virtual_joint'].joint_dof
            if base_weight is None:
                base_weight_vec = np.ones(base_joint_dof, dtype=np.float64)
            else:
                base_weight_vec = np.broadcast_to(
                    np.asarray(base_weight, dtype=np.float64),
                    (base_joint_dof,)).copy()
            existing_awl = list(kwargs.pop('additional_weight_list', []) or [])
            existing_awl.append((_base_state['root_link'], base_weight_vec))
            kwargs['additional_weight_list'] = existing_awl
        elif base_weight is not None:
            logger.warning(
                'base_weight is ignored when use_base is False')
        try:
            additional_jacobi = additional_jacobi or []
            additional_vel = additional_vel or []
            target_coords = listify(target_coords)
            # Re-pair each link_list chain with its corresponding move_target
            # before deriving anything else (union_link_list, joint_list, etc.)
            # so the fix takes effect for every downstream path, not just the
            # per-task Jacobian in inverse_kinematics_loop.
            if (isinstance(link_list, list) and len(link_list) > 0
                    and isinstance(link_list[0], list)):
                link_list = self._reorder_link_lists_for_move_targets(
                    link_list, listify(move_target))
            if callable(union_link_list):
                union_link_list = union_link_list(link_list)
            else:
                union_link_list = self.calc_union_link_list(link_list)

            if thre is None:
                if isinstance(move_target, list):
                    thre = [0.001] * len(move_target)
                else:
                    thre = [0.001]
            if rthre is None:
                if isinstance(move_target, list):
                    rthre = [np.deg2rad(1)] * len(move_target)
                else:
                    rthre = [np.deg2rad(1)]

            # store current angle vector
            joint_list = list(
                set([l.joint for l in union_link_list] + self.joint_list))
            if None in joint_list:
                logger.error('All links in link_list must have a parent joint')
                return True
            av0 = [j.joint_angle() for j in joint_list]
            c0 = None
            if self.parent is None:
                c0 = self.copy_worldcoords()
            success = True
            # (old-analysis-level (send-all union-link-list :analysis-level))
            # (send-all union-link-list :analysis-level :coords)

            # argument check
            if link_list is None or move_target is None:
                logger.error('both :link-list and :move-target required')
                return True
            # Check if no constraint at all
            if np.sum(position_mask) == 0 and np.sum(rotation_mask) == 0:
                return True
            if not isinstance(link_list[0], list):
                link_list = [link_list]
            move_target = listify(move_target)
            position_mask = listify(position_mask)
            rotation_mask = listify(rotation_mask)
            thre = listify(thre)
            rthre = listify(rthre)

            if not (len(position_mask)
                    == len(rotation_mask)
                    == len(move_target)
                    == len(link_list)
                    == len(target_coords)):
                logger.error('list length differ : position_mask %s'
                             ', rotation_mask %s, move_target %s '
                             'link_list %s, target_coords %s',
                             len(position_mask), len(rotation_mask),
                             len(move_target), len(link_list), len(target_coords))
                return False

            if len(additional_jacobi) != len(additional_vel):
                logger.error('list length differ : additional_jacobi %s, '
                             'additional_vel %s',
                             len(additional_jacobi), len(additional_vel))
                return False

            tmp_additional_jacobi = map(
                lambda aj: aj(link_list) if callable(aj) else aj,
                additional_jacobi)
            if (not cog_null_space) and target_centroid_pos is not None:
                additional_jacobi_dimension = self.calc_target_axis_dimension(
                    np.array([0, 0, 0]), normalize_mask(cog_translation_axis))
            else:
                additional_jacobi_dimension = 0
            additional_jacobi_dimension += sum(map(lambda aj: (
                aj(link_list) if callable(aj) else aj).shape[0],
                tmp_additional_jacobi))
            ik_args = self.inverse_kinematics_args(
                union_link_list=union_link_list,
                position_mask=position_mask,
                rotation_mask=rotation_mask,
                # evaluate additional-jacobi function and
                # calculate row dimension of additional_jacobi
                additional_jacobi_dimension=additional_jacobi_dimension,
                **kwargs)
            # self.reset_joint_angle_limit_weight_old(union_link_list) ;; reset
            # weight

            # inverse_kinematics loop
            loop = 0
            while loop < stop:
                loop += 1
                target_coords = list(map(
                    lambda x: x() if callable(x) else x,
                    target_coords))
                dif_pos = list(map(lambda mv, tc, pmask:
                                   mv.difference_position(tc, position_mask=pmask),
                                   move_target, target_coords, position_mask))
                dif_rot = list(map(lambda mv, tc, rmask:
                                   mv.difference_rotation(
                                       tc, rotation_mask=rmask,
                                       rotation_mirror=rotation_mirror),
                                   move_target, target_coords, rotation_mask))

                # Apply translation tolerance in target_coords' local frame
                # Note: tol > 0 check ensures 0.0 means "no special tolerance"
                if translation_tolerance is not None:
                    for i, (mt, tc) in enumerate(zip(move_target, target_coords)):
                        # Calculate error in target_coords' local frame
                        world_error = tc.worldpos() - mt.worldpos()
                        local_error = tc.worldrot().T @ world_error
                        for axis_idx, tol in enumerate(translation_tolerance):
                            if tol is not None and tol > 0:
                                if abs(local_error[axis_idx]) <= tol:
                                    # Zero out the corresponding dif_pos component
                                    # dif_pos is in move_target's frame, so transform
                                    target_axis_in_mt = mt.worldrot().T @ tc.worldrot()[:, axis_idx]
                                    dif_pos[i] -= (dif_pos[i] @ target_axis_in_mt) * target_axis_in_mt

                # Apply rotation tolerance: if error is within tolerance,
                # treat as reached (set dif to 0)
                if rotation_tolerance is not None:
                    for i, dr in enumerate(dif_rot):
                        for axis_idx, tol in enumerate(rotation_tolerance):
                            if tol is not None and tol > 0 and abs(dr[axis_idx]) <= tol:
                                dif_rot[i][axis_idx] = 0.0

                if loop == 1 and self.ik_convergence_check(
                        dif_pos, dif_rot, thre, rthre):
                    # Don't early-exit while a CoG target is still
                    # unsatisfied. Otherwise the iteration-1 fast-path
                    # silently skips ``inverse_kinematics_loop`` (and
                    # therefore the CoG Jacobian augmentation) when the
                    # end-effector errors happen to already be zero.
                    cog_ok = True
                    if target_centroid_pos is not None and not cog_null_space:
                        cur_cog = self.update_mass_properties()[
                            'total_centroid']
                        axis_mask = normalize_mask(cog_translation_axis)
                        sel = np.where(np.asarray(axis_mask) == 1)[0]
                        cog_err = float(np.linalg.norm(
                            (np.asarray(target_centroid_pos)
                             - cur_cog)[sel]))
                        if cog_err > centroid_thre:
                            cog_ok = False
                    if cog_ok:
                        success = 'ik-succeed'
                        break

                success = self.inverse_kinematics_loop(
                    dif_pos, dif_rot,
                    target_coords=target_coords,
                    periodic_time=periodic_time,
                    stop=stop,
                    loop=loop,
                    position_mask=position_mask,
                    rotation_mask=rotation_mask,
                    rotation_mirror=rotation_mirror,
                    move_target=move_target,
                    link_list=link_list,
                    union_link_list=union_link_list,
                    thre=thre,
                    rthre=rthre,
                    additional_jacobi=additional_jacobi,
                    additional_vel=additional_vel,
                    centroid_thre=centroid_thre,
                    target_centroid_pos=target_centroid_pos,
                    centroid_offset_func=centroid_offset_func,
                    cog_translation_axis=cog_translation_axis,
                    cog_null_space=cog_null_space,
                    **ik_args)
                if success == 'ik-succeed':
                    break

            if target_centroid_pos is not None:
                self.update_mass_properties()

            target_coords = list(map(lambda x: x() if callable(x) else x,
                                     target_coords))
            dif_pos = list(map(lambda mv, tc, pmask:
                               mv.difference_position(tc, position_mask=pmask),
                               move_target, target_coords, position_mask))
            dif_rot = list(map(lambda mv, tc, rmask:
                               mv.difference_rotation(
                                   tc, rotation_mask=rmask,
                                   rotation_mirror=rotation_mirror),
                               move_target, target_coords, rotation_mask))

            # success
            success = self.ik_convergence_check(dif_pos, dif_rot, thre, rthre)

            # reset joint angle limit weight
            self.reset_joint_angle_limit_weight(union_link_list)

            if not success and warn_if_fail:
                self._warn_ik_failure(
                    loop, move_target, dif_pos, dif_rot, thre, rthre,
                    revert_if_fail)

            # TODO(add collision check)
            if success or not revert_if_fail:
                # Apply joint limit table constraints to ensure
                # bidirectional dependencies are satisfied
                return self.apply_joint_limit_table_constraints()

            # reset angle vector
            for joint, angle in zip(joint_list, av0):
                joint.joint_angle(angle)
            if c0 is not None:
                self.newcoords(c0)
            return False
        finally:
            if _base_state is not None:
                self._detach_virtual_base_joint(_base_state)

    def _warn_ik_failure(self, n_iteration, move_target, dif_pos, dif_rot,
                         thre, rthre, reverted):
        """Log why inverse_kinematics did not converge.

        Parameters
        ----------
        n_iteration : int
            Number of iterations run.
        move_target : list[skrobot.coordinates.CascadedCoords]
            End-effector frames.
        dif_pos : list[numpy.ndarray]
            Remaining (masked) position error [m] per move_target.
        dif_rot : list[numpy.ndarray]
            Remaining (masked) rotation error [rad] per move_target.
        thre : list[float]
            Position thresholds [m].
        rthre : list[float]
            Rotation thresholds [rad].
        reverted : bool
            Whether the joint angles are put back to the initial pose.
        """
        errors = []
        for mt, dp, dr, pt, rt in zip(
                move_target, dif_pos, dif_rot, thre, rthre):
            errors.append(
                '{}: position error {:.4f} m (threshold {:.4f} m), '
                'rotation error {:.1f} deg (threshold {:.1f} deg)'.format(
                    getattr(mt, 'name', None) or 'move_target',
                    LA.norm(dp), pt,
                    np.rad2deg(LA.norm(dr)), np.rad2deg(rt)))
        if reverted:
            after = 'joint angles were reverted to the initial pose'
        else:
            after = 'joint angles were left at the last iterate'
        logger.warning(
            'inverse_kinematics failed after %d iterations: %s; %s. '
            'The target may be out of reach; check it, or retry with '
            'batch_inverse_kinematics.',
            n_iteration, '; '.join(errors), after)

    def ik_convergence_check(self, dif_pos, dif_rot, thre, rthre):
        """Check IK convergence.

        Parameters
        ----------
        dif_pos : list of np.ndarray
            Position differences for each target.
        dif_rot : list of np.ndarray
            Rotation differences for each target.
        thre : list of float
            Position error thresholds.
        rthre : list of float
            Rotation error thresholds.

        Returns
        -------
        bool
            True if converged, False otherwise.
        """
        for i in range(len(dif_pos)):
            if LA.norm(dif_pos[i]) > thre[i]:
                return False
        for i in range(len(dif_rot)):
            if LA.norm(dif_rot[i]) > rthre[i]:
                return False
        return True

    def calc_inverse_jacobian(self, jacobi,
                              manipulability_limit=0.1,
                              manipulability_gain=0.001,
                              weight=None,
                              *args, **kwargs):
        return jacobian_inverse(jacobi, manipulability_limit,
                                manipulability_gain, weight)

    def calc_joint_angle_speed_gain(self, union_link_list,
                                    dav,
                                    periodic_time):
        n_joint_dimension = self.calc_target_joint_dimension(union_link_list)
        av = np.zeros(n_joint_dimension)
        i = 0
        link_index = 0
        while link_index < len(union_link_list):
            j = union_link_list[link_index].joint
            for k in range(j.joint_dof):
                av[i + k] = j.calc_angle_speed_gain(dav, i, periodic_time)
            i += j.joint_dof
            link_index += 1
        return av

    def calc_joint_angle_speed(self,
                               union_vel,
                               angle_speed=None,
                               angle_speed_blending=0.5,
                               jacobi=None,
                               j_sharp=None,
                               null_space=None,
                               *args, **kwargs):
        # argument check
        if jacobi is None and j_sharp is None:
            logger.warning(
                'jacobi(j) or j_sharp(J#) is required '
                'in calc_joint_angle_speed')
            return null_space
        n_joint_dimension = jacobi.shape[1]

        # dav = J#x + (I - J#J)y
        # calculate J#x
        j_sharp_x = np.dot(j_sharp, union_vel)

        # add angle-speed to J#x using angle-speed-blending
        if angle_speed is not None:
            j_sharp_x = midpoint(angle_speed_blending,
                                 j_sharp_x,
                                 angle_speed)
        # if use null space
        t = type(null_space)
        if (t is list or t is np.ndarray) and \
           n_joint_dimension == len(null_space):
            I_matrix = np.eye(n_joint_dimension)
            j_sharp_x += np.matmul(I_matrix - np.matmul(j_sharp, jacobi),
                                   null_space)
        return j_sharp_x

    def calc_target_axis_dimension(self, rotation_mask, position_mask,
                                     rotation_mirror=None):
        """Calculate target axis dimension from masks.

        Parameters
        ----------
        rotation_mask : numpy.ndarray or list
            Rotation mask (1=constrained, 0=free).
        position_mask : numpy.ndarray or list
            Position mask (1=constrained, 0=free).
        rotation_mirror : str or None
            Mirror axis for rotation. When specified, rotation dimension
            is always 3 (full) to handle 180-degree flips.

        Returns
        -------
        dim : int
            Total dimension of constrained axes.
        """
        # Fast path for single 3-element ndarray masks: sum three
        # entries directly without the list-wrapping dance.
        if (isinstance(position_mask, np.ndarray)
                and position_mask.shape == (3,)
                and isinstance(rotation_mask, np.ndarray)
                and rotation_mask.shape == (3,)):
            p = (int(position_mask[0]) + int(position_mask[1])
                 + int(position_mask[2]))
            if rotation_mirror is not None:
                return p + 3
            return p + (int(rotation_mask[0]) + int(rotation_mask[1])
                        + int(rotation_mask[2]))

        # General path for list-of-masks / legacy inputs.
        if not isinstance(position_mask, list) or _is_single_mask(position_mask):
            position_mask = [position_mask]
        if not isinstance(rotation_mask, list) or _is_single_mask(rotation_mask):
            rotation_mask = [rotation_mask]

        if len(rotation_mask) != len(position_mask):
            raise ValueError('list length differ: '
                             'len(position_mask)!=len(rotation_mask) '
                             '{}!={}'.
                             format(len(position_mask),
                                    len(rotation_mask)))

        dim = 0
        for pmask, rmask in zip(position_mask, rotation_mask):
            dim += _count_dim(pmask)
            # When rotation_mirror is specified, use full 3 dimensions
            if rotation_mirror is not None:
                dim += 3
            else:
                dim += _count_dim(rmask)
        return dim

    def find_link_route(self, to, frm=None):
        def _check_type(obj):
            if obj is not None and not isinstance(obj, Link):
                raise TypeError('Support only Link class. '
                                'get type=={}'.format(type(obj)))
        _check_type(to)
        _check_type(frm)
        pl = to.parent_link
        # if to is not included in self.link_list, just trace parent-link
        if pl and to not in self.link_list:
            return self.find_link_route(pl, frm)
        # if self.link_list, append "to" link
        if pl and not (to == frm):
            return self.find_link_route(pl, frm) + [to]
        # if link_route, just return "frm" link
        if pl and to == frm:
            return [frm]

        # parent is None
        return []

    def link_lists(self, to, frm=None):
        """Find link list from to link to frm link."""
        ret1 = self.find_link_route(to, frm)
        if frm and not ret1[0] == frm:
            ret2 = self.find_link_route(frm, ret1[0])
            ret1 = ret2[::-1] + ret1
        return ret1

    def find_link_path(self, src_link, target_link):
        """Find paths of src_link to target_link

        Parameters
        ----------
        src_link : skrobot.model.link.Link
            source link.
        target_link : skrobot.model.link.Link
            target link.

        Returns
        -------
        ret : List[skrobot.model.link.Link]
            If the links are connected, return Link list.
            Otherwise, return an empty list.
        """
        paths, _ = find_link_path(
            src_link, target_link)
        return paths

    def calc_union_link_list(self, link_list):
        if not isinstance(link_list, list):
            raise TypeError('Input should be `list`, get type=={}'
                            .format(type(link_list)))
        if len(link_list) == 0:
            return link_list
        elif not isinstance(link_list[0], list):
            return link_list
        elif len(link_list) == 1:
            return link_list[0]
        else:
            return list(OrderedSet(list(itertools.chain(*link_list))))

    def calc_target_joint_dimension(self, link_list):
        return calc_target_joint_dimension(
            map(lambda l: l.joint, self.calc_union_link_list(link_list)))

    def calc_jacobian_from_link_list(self,
                                     move_target,
                                     link_list=None,
                                     transform_coords=None,
                                     position_mask=None,
                                     rotation_mask=None,
                                     rotation_mirror=None,
                                     col_offset=0,
                                     dim=None,
                                     jacobian=None,
                                     additional_jacobi_dimension=0,
                                     n_joint_dimension=None,
                                     *args, **kwargs):
        assert self._relevance_predicate_table is not None, \
            "relevant table must be set beforehand"

        # Handle legacy parameters for backwards compatibility
        if 'translation_axis' in kwargs:
            if position_mask is None:
                position_mask, _ = convert_legacy_axis_to_mask(
                    kwargs.pop('translation_axis'))
            else:
                kwargs.pop('translation_axis')
        if 'rotation_axis' in kwargs:
            if rotation_mask is None:
                rotation_mask, mirror = convert_legacy_axis_to_mask(
                    kwargs.pop('rotation_axis'))
                if mirror is not None and rotation_mirror is None:
                    rotation_mirror = mirror
            else:
                kwargs.pop('rotation_axis')

        # Resolve mask parameters
        position_mask, rotation_mask, rotation_mirror = self._resolve_mask_params(
            position_mask, rotation_mask, rotation_mirror)

        if link_list is None:
            link_list = self.link_list
        if transform_coords is None:
            transform_coords = move_target
        if dim is None:
            dim = self.calc_target_axis_dimension(
                rotation_mask, position_mask,
                rotation_mirror=rotation_mirror) + additional_jacobi_dimension
        if n_joint_dimension is None:
            n_joint_dimension = self.calc_target_joint_dimension(link_list)
        if jacobian is None:
            jacobian = np.zeros((dim, n_joint_dimension), dtype=np.float32)

        union_link_list = self.calc_union_link_list(link_list)
        if not isinstance(link_list[0], list):
            link_lists = [link_list]
        else:
            link_lists = link_list
        if not isinstance(move_target, list):
            move_targets = [move_target]
        else:
            move_targets = move_target
        if not isinstance(transform_coords, list):
            transform_coords = [transform_coords]
        # Convert masks to lists for iteration
        if not isinstance(rotation_mask, list):
            rotation_masks = [rotation_mask]
        else:
            rotation_masks = rotation_mask
        if not isinstance(position_mask, list):
            position_masks = [position_mask]
        else:
            position_masks = position_mask

        # Delegate the per-joint Jacobian kernel to
        # ``calc_jacobian_from_joint_list`` -- the single source of truth.
        # ``check_relevance='auto'`` reproduces this method's historical
        # ``_is_relevant`` filtering exactly for the robot's own joints, so
        # results are byte-for-byte unchanged; the joint-list method merely
        # indexes the same columns by joint instead of by ``link.joint``.
        n_targets = len(move_targets)

        def _broadcast(seq):
            # A scalar mask / single transform_coords listifies to length 1;
            # broadcast across targets so the per-target zip in the delegate
            # does not truncate when there is more than one move_target.
            if len(seq) == 1 and n_targets > 1:
                return list(seq) * n_targets
            return seq

        union_joint_list = [ul.joint for ul in union_link_list]
        joint_lists = [[link.joint for link in sub] for sub in link_lists]

        return self.calc_jacobian_from_joint_list(
            union_joint_list,
            move_targets,
            joint_list=joint_lists,
            transform_coords=_broadcast(transform_coords),
            position_mask=_broadcast(position_masks),
            rotation_mask=_broadcast(rotation_masks),
            rotation_mirror=rotation_mirror,
            col_offset=col_offset,
            dim=dim,
            jacobian=jacobian,
            additional_jacobi_dimension=additional_jacobi_dimension,
            n_joint_dimension=n_joint_dimension,
            check_relevance='auto',
        )

    def calc_jacobian_from_joint_list(self,
                                      union_joint_list,
                                      move_target,
                                      joint_list=None,
                                      transform_coords=None,
                                      position_mask=None,
                                      rotation_mask=None,
                                      rotation_mirror=None,
                                      col_offset=0,
                                      dim=None,
                                      jacobian=None,
                                      additional_jacobi_dimension=0,
                                      n_joint_dimension=None,
                                      check_relevance='auto',
                                      *args, **kwargs):
        """Compute the Jacobian with columns indexed directly by joints.

        This is the ``joint_list`` analogue of
        :meth:`calc_jacobian_from_link_list`.  That method takes a
        ``link_list`` and derives the actuated joints indirectly via
        ``link.joint``; here the joints are given directly, so the columns
        of the returned Jacobian correspond, in order, to
        ``union_joint_list`` (each joint contributing ``joint.joint_dof``
        columns).

        A joint contributes to a given ``move_target`` iff it appears in
        that target's ``joint_list`` (the joints along the kinematic chain
        from the target back to the root) *and* the relevance check
        (``check_relevance``) allows it.  The per-target membership rule is
        what lets the column set be an arbitrary union of joints, e.g.
        spanning multiple bodies or virtual contact joints.

        With ``check_relevance='auto'`` (the default) this method is a
        complete superset of :meth:`calc_jacobian_from_link_list`: for the
        robot's own joints it reproduces that method's relevance filtering
        exactly, while for joints outside the relevance table it falls back
        to pure membership.  ``calc_jacobian_from_link_list`` is implemented
        by delegating here.

        Parameters
        ----------
        union_joint_list : list[skrobot.model.Joint]
            Joints forming the Jacobian columns, in order.  The number of
            columns equals ``sum(j.joint_dof for j in union_joint_list)``.
        move_target : skrobot.coordinates.Coordinates or list
            End-effector coordinate frame(s).
        joint_list : list[skrobot.model.Joint] or list[list] or None
            Per-``move_target`` list of joints contained in that target's
            kinematic chain.  Flat for a single target, nested (one list
            per target) for multiple targets.  When ``None`` it is derived
            from each target as the chain from the target's parent link
            back to the root.
        transform_coords : skrobot.coordinates.Coordinates or list or None
            Frame(s) the error is expressed in.  Defaults to ``move_target``.
        position_mask, rotation_mask, rotation_mirror
            Axis constraint specification, same semantics as
            :meth:`calc_jacobian_from_link_list`.
        col_offset : int
            Column index at which to start writing.
        dim : int or None
            Row dimension of the Jacobian.  Defaults to the sum of the
            per-target task dimensions plus ``additional_jacobi_dimension``.
        jacobian : numpy.ndarray or None
            Pre-allocated output matrix.  Allocated when ``None``.
        additional_jacobi_dimension : int
            Extra rows to reserve below the kinematic block.
        n_joint_dimension : int or None
            Column dimension.  Defaults to the total DoF of
            ``union_joint_list``.
        check_relevance : {'auto', True, False}
            How to filter a joint that is in a target's membership list but
            may not actually move it.  ``'auto'`` (default) uses the
            relevance table for known robot joints and trusts membership for
            unknown joints -- a superset of
            :meth:`calc_jacobian_from_link_list`.  ``True`` always consults
            the relevance table (an unknown joint is excluded, exactly like
            :meth:`_is_relevant`).  ``False`` ignores relevance and trusts
            membership only.

        Returns
        -------
        numpy.ndarray
            The Jacobian matrix.
        """
        # Handle legacy parameters for backwards compatibility
        if 'translation_axis' in kwargs:
            if position_mask is None:
                position_mask, _ = convert_legacy_axis_to_mask(
                    kwargs.pop('translation_axis'))
            else:
                kwargs.pop('translation_axis')
        if 'rotation_axis' in kwargs:
            if rotation_mask is None:
                rotation_mask, mirror = convert_legacy_axis_to_mask(
                    kwargs.pop('rotation_axis'))
                if mirror is not None and rotation_mirror is None:
                    rotation_mirror = mirror
            else:
                kwargs.pop('rotation_axis')

        # Resolve mask parameters
        position_mask, rotation_mask, rotation_mirror = \
            self._resolve_mask_params(
                position_mask, rotation_mask, rotation_mirror)

        move_targets = listify(move_target)
        n = len(move_targets)

        if transform_coords is None:
            transform_coords = list(move_targets)
        else:
            transform_coords = listify(transform_coords)

        # Per-target joint chains.  Default: the chain from each target's
        # parent link back to the root (the joint-list counterpart of the
        # default ``link_list`` in the link-based methods).
        if joint_list is None:
            joint_lists = [
                [link.joint for link in self.link_lists(mt.parent)
                 if link.joint is not None]
                for mt in move_targets
            ]
        elif len(joint_list) > 0 and isinstance(joint_list[0], list):
            joint_lists = joint_list
        else:
            joint_lists = [joint_list]

        # Multi-end-effector inputs are consumed pairwise via zip(); guard
        # against silent truncation when a per-target argument does not match
        # the number of move targets (e.g. a flat joint_list passed with
        # several targets would otherwise fill only the first target block).
        if len(joint_lists) != n:
            raise ValueError(
                'joint_list must provide one chain per move_target '
                '({} chains for {} move targets).'.format(
                    len(joint_lists), n))
        if len(transform_coords) != n:
            raise ValueError(
                'transform_coords must match the number of move targets '
                '({} given for {} move targets).'.format(
                    len(transform_coords), n))

        rotation_masks = rotation_mask if isinstance(rotation_mask, list) \
            else [rotation_mask] * n
        position_masks = position_mask if isinstance(position_mask, list) \
            else [position_mask] * n
        if len(rotation_masks) != n or len(position_masks) != n:
            raise ValueError(
                'position_mask/rotation_mask lists must match the number of '
                'move targets ({} expected).'.format(n))

        if n_joint_dimension is None:
            n_joint_dimension = calc_target_joint_dimension(union_joint_list)
        jdim = calc_target_joint_dimension(union_joint_list)

        per_target_dims = [
            self.calc_target_axis_dimension(
                rmask, pmask, rotation_mirror=rotation_mirror)
            for rmask, pmask in zip(rotation_masks, position_masks)
        ]
        if dim is None:
            dim = sum(per_target_dims) + additional_jacobi_dimension
        if jacobian is None:
            jacobian = np.zeros((dim, n_joint_dimension), dtype=np.float32)

        # Resolve, per target, whether ``check_relevance`` is in effect and
        # the Link used for the relevance lookup (hoisted out of the loop).
        if check_relevance not in ('auto', True, False):
            raise ValueError(
                "check_relevance must be 'auto', True or False, got %r"
                % (check_relevance,))
        relevance_on = check_relevance is not False

        # Hoist per-target invariants out of the per-joint loop.
        task_data = []
        for (jl, mt, tc, rmask, pmask, row_stride) in zip(
                joint_lists, move_targets, transform_coords,
                rotation_masks, position_masks, per_target_dims):
            task_data.append((
                set(id(j) for j in jl),
                mt,
                tc,
                rmask,
                pmask,
                mt.worldpos(),
                tc.worldrot().T,
                row_stride,
                self._resolve_to_link(mt) if relevance_on else None,
            ))

        def contributes(joint, joint_id, joint_set, target_link):
            if joint_id not in joint_set:
                return False
            if not relevance_on:
                return True
            if check_relevance == 'auto':
                return self._relevance_allows(joint, target_link)
            # check_relevance is True: strict, exactly like _is_relevant.
            table = self._relevance_predicate_table
            if table is None or target_link is None:
                return True
            return bool(table.get((joint, target_link), False))

        col_end = col_offset + jdim

        if len(task_data) == 1:
            # Single-move_target fast path: unroll the one-element task loop
            # (row is always 0), mirroring calc_jacobian_from_link_list.  The
            # scratch Coordinates is only allocated for the non-Rotational
            # fall-through.
            (joint_set, mt, transform_coord, rot_mask, pos_mask,
             mt_pos, tc_wrot_T, _row_stride, target_link) = task_data[0]
            # Inline the membership + relevance test to avoid a per-joint
            # Python call on this hot path.  ``rel_table`` is the relevance
            # table when relevance applies (else None); ``strict`` marks
            # check_relevance=True (out-of-table joints excluded, exactly
            # like _is_relevant).
            rel_table = (self._relevance_predicate_table
                         if relevance_on and target_link is not None
                         else None)
            strict = check_relevance is True
            world_default_coords = None
            col = col_offset
            for joint in union_joint_list:
                if col >= col_end:
                    break
                do_fill = id(joint) in joint_set
                if do_fill and rel_table is not None:
                    verdict = rel_table.get((joint, target_link))
                    # Match the truthiness semantics of _relevance_allows /
                    # contributes() exactly (independent of the verdict's
                    # concrete type): 'auto' includes out-of-table (None)
                    # joints and any truthy verdict; strict excludes
                    # out-of-table joints (None -> False).
                    do_fill = bool(verdict) if strict \
                        else (verdict is None or bool(verdict))
                if do_fill:
                    paxis = joint.axis
                    if joint.joint_dof <= 1 and not isinstance(
                            paxis, np.ndarray):
                        paxis = convert_to_axis_vector(paxis)
                    child_link = joint.child_link
                    parent_link = joint.parent_link
                    default_coords = joint.default_coords

                    if type(joint) is RotationalJoint:
                        parent_rot = parent_link.worldcoords()._rotation
                        world_default_rot = np.dot(
                            parent_rot, default_coords._rotation)
                        z_world = np.dot(world_default_rot, paxis)
                        j_rot = np.dot(tc_wrot_T, z_world)
                        p_diff = np.dot(
                            tc_wrot_T, mt_pos - child_link.worldpos())
                        j_translation = cross_product(j_rot, p_diff)
                        j_translation = select_by_mask(
                            j_translation, pos_mask)
                        n_trans = len(j_translation)
                        jacobian[:n_trans, col] = j_translation
                        j_rotation = select_by_mask(j_rot, rot_mask)
                        jacobian[n_trans:n_trans + len(j_rotation),
                                 col] = j_rotation
                    else:
                        if world_default_coords is None:
                            world_default_coords = Coordinates()
                        parent_link.worldcoords().transform(
                            default_coords, out=world_default_coords)
                        jacobian = joint.calc_jacobian(
                            jacobian, 0, col, joint, paxis,
                            child_link, world_default_coords,
                            mt, transform_coord, rot_mask, pos_mask)
                col += joint.joint_dof
            return jacobian

        world_default_coords = Coordinates()

        col = col_offset
        for joint in union_joint_list:
            if col >= col_end:
                break
            joint_id = id(joint)
            row = 0
            for (joint_set, mt, transform_coord, rot_mask, pos_mask,
                 mt_pos, tc_wrot_T, row_stride, target_link) in task_data:
                if contributes(joint, joint_id, joint_set, target_link):
                    paxis = joint.axis
                    if joint.joint_dof <= 1 and not isinstance(
                            paxis, np.ndarray):
                        paxis = convert_to_axis_vector(paxis)
                    child_link = joint.child_link
                    parent_link = joint.parent_link
                    default_coords = joint.default_coords

                    if type(joint) is RotationalJoint:
                        # Inline ``parent_rot @ default_rot @ paxis`` -- the
                        # same optimisation used in
                        # calc_jacobian_from_link_list.
                        parent_rot = parent_link.worldcoords()._rotation
                        world_default_rot = np.dot(
                            parent_rot, default_coords._rotation)
                        z_world = np.dot(world_default_rot, paxis)
                        j_rot = np.dot(tc_wrot_T, z_world)
                        p_diff = np.dot(
                            tc_wrot_T,
                            mt_pos - child_link.worldpos())
                        j_translation = cross_product(j_rot, p_diff)
                        j_translation = select_by_mask(
                            j_translation, pos_mask)
                        n_trans = len(j_translation)
                        jacobian[row:row + n_trans, col] = j_translation
                        j_rotation = select_by_mask(j_rot, rot_mask)
                        jacobian[row + n_trans:row + n_trans
                                 + len(j_rotation), col] = j_rotation
                    else:
                        parent_link.worldcoords().transform(
                            default_coords, out=world_default_coords)
                        jacobian = joint.calc_jacobian(
                            jacobian, row, col, joint, paxis,
                            child_link, world_default_coords,
                            mt, transform_coord,
                            rot_mask, pos_mask)
                row += row_stride
            col += joint.joint_dof
        return jacobian

    @property
    def interlocking_joint_pairs(self):
        """Interlocking joint pairs.

        pairs are [(joint0, joint1), ...] If users want to use
        interlocking joints, please overwrite this method.
        """
        return []

    def calc_jacobian_for_interlocking_joints(
            self, link_list, interlocking_joint_pairs=None):
        if interlocking_joint_pairs is None:
            interlocking_joint_pairs = self.interlocking_joint_pairs
        union_link_list = self.calc_union_link_list(link_list)
        joint_list = list(filter(lambda j: j is not None,
                                 [l.joint for l in union_link_list]))
        pairs = list(
            filter(lambda pair:
                   not ((pair[0] not in joint_list)
                        and (pair[1] not in joint_list)),
                   interlocking_joint_pairs))
        jacobi = np.zeros((len(pairs),
                           self.calc_target_joint_dimension(union_link_list)),
                          'f')
        for i, pair in enumerate(pairs):
            index = sum(
                [j.joint_dof for j in joint_list[:joint_list.index(
                    pair[0])]])
            jacobi[i][index] = 1.0
            index = sum(
                [j.joint_dof for j in joint_list[:joint_list.index(
                    pair[1])]])
            jacobi[i][index] = -1.0
        return jacobi

    def calc_vel_for_interlocking_joints(
            self, link_list,
            interlocking_joint_pairs=None):
        """Calculate 0 velocity for keeping interlocking joint.

        at the same joint angle.
        """
        if interlocking_joint_pairs is None:
            interlocking_joint_pairs = self.interlocking_joint_pairs
        union_link_list = self.calc_union_link_list(link_list)
        joint_list = list(filter(lambda j: j is not None,
                                 [l.joint for l in union_link_list]))
        pairs = list(
            filter(lambda pair:
                   not ((pair[0] not in joint_list)
                        and (pair[1] not in joint_list)),
                   interlocking_joint_pairs))
        vel = np.zeros(len(pairs), 'f')
        return vel

    def self_collision_check(self, ignore_adjacent=True, ignore_pairs=None):
        """Return collision link pair

        Note: This function uses trimesh.collision.CollisionManager internally.
        We need to install python-fcl to use this function.
        If you want to use this function, please install python-fcl by
        `pip install python-fcl`.

        Parameters
        ----------
        ignore_adjacent : bool
            If True (default), pairs of links joined by a joint are not
            reported. Their collision meshes usually overlap at the joint
            in every pose (for example all 19 reported pairs of
            ``skrobot.models.Jedy`` at its initial pose are parent-child
            links), so reporting them made the result True for every pose.
            A link without a collision mesh is skipped over, so a link is
            adjacent to its nearest ancestor that has one.
        ignore_pairs : iterable of 2-tuple of str, optional
            Further pairs of link names not to report, in any order, e.g.
            pairs that already touch at a known collision-free pose.

        Returns
        -------
        is_collision : bool
            True if a collision occurred between any pair of objects
            and False otherwise
        names : set of 2-tuple
            The set of pairwise collisions. Each tuple
            contains two names in alphabetical order indicating
            that the two corresponding objects are in collision.
        """
        if self._collision_manager is None:
            trimesh = _lazy_trimesh()
            self._collision_manager = trimesh.collision.CollisionManager()
            for link in self.link_list:
                transform = link.worldcoords().T()
                mesh = link.collision_mesh
                if mesh is not None:
                    self._collision_manager.add_object(
                        link.name, mesh, transform=transform)
        else:
            for link in self.link_list:
                mesh = link.collision_mesh
                if mesh is not None:
                    transform = link.worldcoords().T()
                    self._collision_manager.set_transform(
                        link.name, transform=transform)
        _, names = self._collision_manager.in_collision_internal(
            return_names=True)
        ignored = set()
        if ignore_adjacent:
            ignored |= self._adjacent_collision_link_pairs()
        if ignore_pairs is not None:
            ignored |= {tuple(sorted(pair)) for pair in ignore_pairs}
        names = {pair for pair in names if tuple(sorted(pair)) not in ignored}
        return len(names) > 0, names

    def _adjacent_collision_link_pairs(self):
        """Sorted name pairs of links joined by a joint.

        Each link with a collision mesh is paired with its nearest ancestor
        that also has one.
        """
        pairs = set()
        for link in self.link_list:
            if link.collision_mesh is None:
                continue
            parent = link.parent_link
            while parent is not None and parent.collision_mesh is None:
                parent = parent.parent_link
            if parent is not None:
                pairs.add(tuple(sorted((link.name, parent.name))))
        return pairs


class BatchIKAttempts(object):
    """Every attempt a batch IK solve ran, including the discarded ones.

    ``attempts_per_pose`` solves each pose several times from different
    seeds and keeps only the best result per pose. The other attempts are
    computed all the same, and on a redundant arm they are often useful --
    they are alternative configurations reaching the same pose. This holds
    them.

    Attempts are ordered by attempt index, not by quality, and the ones
    that never converged are kept too, so filter on :attr:`success`.
    Attempt 0 is the one seeded from the model's current angles when
    ``initial_angles='current'``.

    Successful attempts are *not* guaranteed to be distinct: the seeds are
    random perturbations meant to retry until convergence, not to cover
    the solution manifold, so different seeds routinely land on the same
    configuration. Cluster them yourself if you need different postures.

    Attributes
    ----------
    success : numpy.ndarray
        ``(n_poses, attempts_per_pose)`` bool array.
    errors : numpy.ndarray
        ``(n_poses, attempts_per_pose)`` float array of the combined
        position + rotation error each attempt reached.
    """

    def __init__(self, solutions, success, errors, angle_vector,
                 robot_joint_indices, solution_indices,
                 use_base=None, base_solution_indices=None,
                 base_frame=None):
        self._solutions = solutions
        self.success = success
        self.errors = errors
        self._angle_vector = angle_vector
        self._robot_joint_indices = robot_joint_indices
        self._solution_indices = solution_indices
        self._use_base = use_base
        self._base_solution_indices = base_solution_indices
        self._base_frame = base_frame
        self._angle_vectors = None
        self._base_poses = None

    @property
    def n_attempts(self):
        """int: Number of attempts run per pose."""
        return self._solutions.shape[1]

    @property
    def angle_vectors(self):
        """numpy.ndarray: ``(n_poses, attempts_per_pose, n_dof)``.

        One full angle vector per attempt, with the joints the solve did
        not actuate left at the model's angles at solve time. Expanded on
        first access -- the solver works in its own reduced joint space,
        and this array is the largest thing a solve produces.
        """
        if self._angle_vectors is None:
            solutions = self._solutions
            n_poses, n_attempts, n_cols = solutions.shape
            pairs = [(robot_index, solution_index) for robot_index,
                     solution_index in zip(self._robot_joint_indices,
                                           self._solution_indices)
                     if solution_index < n_cols]
            angle_vectors = np.tile(
                self._angle_vector, (n_poses, n_attempts, 1))
            if pairs:
                robot_index = np.asarray([p[0] for p in pairs],
                                         dtype=np.int64)
                solution_index = np.asarray([p[1] for p in pairs],
                                            dtype=np.int64)
                angle_vectors[:, :, robot_index] = \
                    solutions[:, :, solution_index]
            self._angle_vectors = angle_vectors
        return self._angle_vectors

    @property
    def base_poses(self):
        """list or None: ``n_poses`` lists of per-attempt base poses.

        ``None`` when the solve did not use ``use_base``. Built on first
        access, since it is a Python-level list of
        :class:`~skrobot.coordinates.Coordinates`.
        """
        if self._use_base is None:
            return None
        if self._base_poses is None:
            indices = self._base_solution_indices
            self._base_poses = [
                [RobotModel._virtual_chain_angles_to_base_pose(
                    self._solutions[pose][attempt][indices], self._use_base,
                    self._base_frame)
                 for attempt in range(self.n_attempts)]
                for pose in range(self._solutions.shape[0])
            ]
        return self._base_poses


class BatchIKResult(tuple):
    """Result of :meth:`RobotModel.batch_inverse_kinematics`.

    Unpacks and indexes exactly like the tuple this method has always
    returned -- ``(solutions, success_flags, attempt_counts)``, or
    ``(solutions, base_poses, success_flags, attempt_counts)`` with
    ``use_base`` -- so existing callers are unaffected.

    Prefer the attributes over the tuple positions: they are named the
    same whatever options the solve used, so nothing has to know that
    ``use_base`` shifts the tuple. :attr:`base_poses` is ``None`` when
    ``use_base`` was not requested, rather than absent.
    """

    def __new__(cls, solutions, success_flags, attempt_counts,
                base_poses=None, attempts=None):
        if base_poses is None:
            items = (solutions, success_flags, attempt_counts)
        else:
            items = (solutions, base_poses, success_flags, attempt_counts)
        self = super(BatchIKResult, cls).__new__(cls, items)
        self.solutions = solutions
        self.success_flags = success_flags
        self.attempt_counts = attempt_counts
        self.base_poses = base_poses
        self.attempts = attempts
        return self

    # tuple.__new__ takes the items positionally, so pickle and copy must
    # be told how to rebuild the instance; without this they raise.
    def __getnewargs__(self):
        return (self.solutions, self.success_flags, self.attempt_counts,
                self.base_poses, self.attempts)


# Keyword arguments ``batch_inverse_kinematics`` forwards rather than naming
# in its own signature. Everything else is a typo: forwarding it silently
# would run a different solve than the caller asked for.
_BATCH_IK_FORWARDED_KWARGS = frozenset((
    'translation_axis',       # legacy alias for position_mask
    'rotation_axis',          # legacy alias for rotation_mask/rotation_mirror
    'task_weights',           # multi-EE only
    'joint_limit_avoidance',  # multi-EE + JAX only
))

_batch_ik_known_kwargs_cache = None


def _check_batch_ik_kwargs(kwargs):
    """Raise ``TypeError`` for keyword arguments batch IK does not understand.

    ``batch_inverse_kinematics`` takes ``**kwargs`` so it can forward a few
    options it does not name itself, which also means a misspelled parameter
    used to be dropped without a word -- the solve then quietly ran with the
    default instead of what the caller asked for.

    Parameters
    ----------
    kwargs : dict
        The extra keyword arguments the caller passed.

    Raises
    ------
    TypeError
        If any key is neither a named parameter of
        :meth:`RobotModel.batch_inverse_kinematics` nor one of the options
        it forwards. The message names the closest known parameter when
        there is one.
    """
    global _batch_ik_known_kwargs_cache
    unknown = sorted(set(kwargs) - _BATCH_IK_FORWARDED_KWARGS)
    if not unknown:
        return

    if _batch_ik_known_kwargs_cache is None:
        parameters = inspect.signature(
            RobotModel.batch_inverse_kinematics).parameters
        _batch_ik_known_kwargs_cache = frozenset(
            name for name, parameter in parameters.items()
            if parameter.kind is not parameter.VAR_KEYWORD
            and name != 'self') | _BATCH_IK_FORWARDED_KWARGS

    name = unknown[0]
    message = (
        "batch_inverse_kinematics() got an unexpected keyword argument "
        "'{}'".format(name))
    close = difflib.get_close_matches(
        name, _batch_ik_known_kwargs_cache, n=1, cutoff=0.6)
    if close:
        message += ". Did you mean '{}'?".format(close[0])
    if len(unknown) > 1:
        message += " (also unexpected: {})".format(
            ', '.join(repr(other) for other in unknown[1:]))
    raise TypeError(message)


def _resolve_joint_weights(weights, joint_names, n_opt):
    """Turn a joint-weight request into the vector the batch solver wants.

    Parameters
    ----------
    weights : dict, sequence, or None
        Either a mapping from joint (or joint name) to weight, with every
        joint left out defaulting to 1.0, or one weight per moved joint in
        chain order. A weight above 1 lets that joint take more of the
        motion; below 1 holds it back.
    joint_names : list of str
        Names of the joints the solve moves, in the solver's own order.
    n_opt : int
        Number of joints the solve moves.

    Returns
    -------
    numpy.ndarray or None
        ``(n_opt,)`` weights, or ``None`` when nothing was asked for.
    """
    if weights is None:
        return None
    if isinstance(weights, dict):
        vec = np.ones(n_opt, dtype=np.float64)
        index = {}
        for i, name in enumerate(joint_names):
            if name is not None and name not in index:
                index[name] = i
        for key, value in weights.items():
            name = getattr(key, 'name', key)
            if name not in index:
                raise ValueError(
                    "joint_weights names {!r}, which is not one of the "
                    "joints this solve moves: {}".format(
                        name, ', '.join(str(n) for n in joint_names)))
            vec[index[name]] = float(value)
    else:
        vec = np.array(weights, dtype=np.float64).ravel()
        if vec.shape != (n_opt,):
            raise ValueError(
                "joint_weights must have one entry per moved joint ({}), "
                "got {}".format(n_opt, vec.shape[0]))
    if np.any(vec <= 0):
        raise ValueError("joint_weights must be strictly positive")
    return vec


class RobotModel(CascadedLink):

    def __init__(self, link_list=None, joint_list=None,
                 root_link=None):
        link_list = link_list or []
        joint_list = joint_list or []
        super(RobotModel, self).__init__(link_list, joint_list)

        self.joint_names = []
        for joint in self.joint_list:
            self.joint_names.append(joint.name)
            joint.child_link.add_parent_link(joint.parent_link)
            joint.parent_link.add_child_link(joint.child_link)

        for link in self.link_list:
            self.__dict__[link.name] = link
        for joint in joint_list:
            self.__dict__[joint.name] = joint
        self.urdf_path = None

        self._relevance_predicate_table = \
            self._compute_relevance_predicate_table()

        # Cache for differentiable inverse dynamics function (per backend)
        self._cached_inverse_dynamics_fns = {}  # {backend_name: fn}
        self._cached_inverse_dynamics_link_list = None
        self._cached_inverse_dynamics_mass_hash = None

    def _default_move_target(self, caller):
        """The model's ``end_coords``, or a message saying where to find one.

        Parameters
        ----------
        caller : str
            Name of the method asking, for the message.

        Returns
        -------
        skrobot.coordinates.CascadedCoords or list
            This model's ``end_coords``.

        Raises
        ------
        AttributeError
            When the model has none, naming a sub-model that does. A
            two-armed robot has no single end-effector to default to, so
            ``robot.inverse_kinematics(target)`` used to fail with a bare
            ``'PR2' object has no attribute 'end_coords'``.
        """
        target = getattr(self, 'end_coords', None)
        if target is not None:
            return target
        groups = []
        for name in ('rarm', 'larm', 'rleg', 'lleg', 'head', 'torso'):
            try:
                group = getattr(self, name)
            except Exception:
                continue
            if getattr(group, 'end_coords', None) is not None:
                groups.append(name)
        hint = ''
        if groups:
            hint = (' Call it on the group that has one, for example '
                    'robot.{}.{}(...), or pass move_target='
                    'robot.{}_end_coords.'.format(groups[0], caller,
                                                  groups[0]))
        raise AttributeError(
            '{} has no end_coords, so {}() has no end-effector to move.{}'
            .format(type(self).__name__, caller, hint))

    def reset_pose(self):
        raise NotImplementedError()

    def reset_manip_pose(self):
        raise NotImplementedError()

    def init_pose(self):
        target_angles = np.zeros_like(self.joint_min_angles)
        target_angles = np.clip(target_angles,
                                self.joint_min_angles,
                                self.joint_max_angles)
        return self.angle_vector(target_angles)

    # New naming convention properties with more intuitive full names.
    # These provide access using full names (right_arm, left_arm, etc.)
    # while keeping the abbreviated names (rarm, larm, etc.) available for
    # backward compatibility.

    def _get_limb(self, attr_name):
        """Get limb by attribute name, returning None if not available."""
        try:
            limb = getattr(self, attr_name, None)
            if isinstance(limb, RobotModel):
                return limb
        except NotImplementedError:
            # Some robot models raise NotImplementedError for unsupported limbs
            pass
        return None

    def _get_end_coords(self, attr_name):
        """Get end coords by attribute name, returning None if not available."""
        try:
            coords = getattr(self, attr_name, None)
            if isinstance(coords, CascadedCoords):
                return coords
        except NotImplementedError:
            # Some robot models raise NotImplementedError for unsupported coords
            pass
        return None

    @property
    def right_arm(self):
        """Right arm kinematic chain (alias for rarm)."""
        return self._get_limb('rarm')

    @property
    def left_arm(self):
        """Left arm kinematic chain (alias for larm)."""
        return self._get_limb('larm')

    @property
    def right_leg(self):
        """Right leg kinematic chain (alias for rleg)."""
        return self._get_limb('rleg')

    @property
    def left_leg(self):
        """Left leg kinematic chain (alias for lleg)."""
        return self._get_limb('lleg')

    @property
    def right_arm_end_coords(self):
        """Right arm end effector coordinates (alias for rarm_end_coords)."""
        return self._get_end_coords('rarm_end_coords')

    @property
    def left_arm_end_coords(self):
        """Left arm end effector coordinates (alias for larm_end_coords)."""
        return self._get_end_coords('larm_end_coords')

    @property
    def right_leg_end_coords(self):
        """Right leg end effector coordinates (alias for rleg_end_coords)."""
        return self._get_end_coords('rleg_end_coords')

    @property
    def left_leg_end_coords(self):
        """Left leg end effector coordinates (alias for lleg_end_coords)."""
        return self._get_end_coords('lleg_end_coords')

    @property
    def arm(self):
        """Arm kinematic chain for single-arm robots (alias for rarm)."""
        return self._get_limb('rarm')

    @property
    def arm_end_coords(self):
        """Arm end effector coordinates for single-arm robots."""
        return self._get_end_coords('rarm_end_coords')

    @property
    def leaf_links(self):
        """Get all leaf links (links with no children).

        Leaf links are potential end-effector candidates as they are
        at the end of kinematic chains.

        Returns
        -------
        list of Link
            List of links that have no child links.

        Examples
        --------
        >>> from skrobot.models import PR2
        >>> robot = PR2()
        >>> leaf_links = robot.leaf_links
        >>> print([link.name for link in leaf_links])
        """
        child_links = {link.parent_link for link in self.link_list
                       if link.parent_link is not None}
        return [link for link in self.link_list if link not in child_links]

    def _meshes_from_urdf_visuals(self, visuals):
        meshes = []
        for visual in visuals:
            meshes.extend(self._meshes_from_urdf_visual(visual))
        return meshes

    def _meshes_from_urdf_visual(self, visual):
        if not isinstance(visual, urdf.Visual):
            raise TypeError('visual must be urdf.Visual, but got: {}'
                            .format(type(visual)))

        # Imported here, not at module level: skrobot.utils.mesh pulls in
        # trimesh, and this module is careful not to (see _lazy_trimesh).
        from skrobot.utils.mesh import _transform_vertex_normals
        from skrobot.utils.urdf_mesh import _has_material_image
        from skrobot.utils.urdf_mesh import _share_material_images

        trimesh = None
        meshes = []
        for mesh in visual.geometry.meshes:
            if trimesh is None:
                trimesh = _lazy_trimesh()
            # ``copy`` drops the cache, which is where normals loaded from
            # the mesh file live.  Carry them over by hand: they record which
            # edges the author meant to be smooth, and averaging face normals
            # later cannot recover that.  They are re-attached after the
            # transforms below, mapped through ``_transform_vertex_normals``
            # rather than by ``apply_transform``, whose plain matrix multiply
            # is wrong for a mirroring scale such as ``1 -1 1``.
            authored_normals = mesh._cache.cache.get('vertex_normals')
            source = mesh
            mesh = mesh.copy()
            # copy() duplicates the texture images too; the loaded mesh's
            # are shared between loads of one file (urdf_mesh), so keep
            # those: images are only read from here on
            _share_material_images(source, mesh)
            if authored_normals is not None \
                    and len(authored_normals) != len(mesh.vertices):
                authored_normals = None

            # rescale
            if visual.geometry.mesh is not None:
                if visual.geometry.mesh.scale is not None:
                    # Apply the scale as a transform rather than multiplying
                    # the vertices directly. A scale with a negative
                    # determinant (e.g. ``1 -1 1`` used to mirror a mesh)
                    # reverses the triangle winding order; ``apply_transform``
                    # flips the faces back so the normals keep pointing
                    # outward. Without this the renderer's backface culling
                    # hides the surfaces and the mesh looks see-through.
                    # This mirrors the handling already used for collision
                    # meshes (see ``Link.collision_mesh`` in utils/urdf.py).
                    scale_transform = np.eye(4)
                    scale_transform[:3, :3] = np.diag(
                        visual.geometry.mesh.scale)
                    mesh.apply_transform(scale_transform)
                    if authored_normals is not None:
                        authored_normals = _transform_vertex_normals(
                            authored_normals, scale_transform)

            texture = None
            if visual.material is not None \
                    and visual.material.texture is not None:
                texture = visual.material.texture
            if texture is not None and texture.image is None \
                    and texture.filename:
                warnings.warn('texture image {} could not be loaded'.format(
                    texture.filename))
            # A URDF <texture> paints a mesh whose file brings UVs but no
            # image of its own (PR2's wheel.obj, or a dae). One without UVs
            # (an STL) has nowhere to put it and keeps its colour.
            uv = getattr(mesh.visual, 'uv', None)
            own_image = getattr(
                getattr(mesh.visual, 'material', None), 'image', None)
            if texture is not None and texture.image is not None \
                    and uv is not None and len(uv) == len(mesh.vertices) \
                    and own_image is None:
                mesh.visual = trimesh.visual.TextureVisuals(
                    uv=uv, image=texture.image)

            # A textured mesh keeps its texture (ViserViewer draws it);
            # Link.concatenated_visual_mesh bakes it to vertex colours for
            # the other viewers. keep_texture(False) bakes it here instead.
            keep = (urdf._CONFIGURABLE_VALUES.get('keep_texture', True)
                    and getattr(mesh.visual, 'uv', None) is not None
                    and _has_material_image(mesh))
            if not keep and \
                    not isinstance(mesh.visual, trimesh.visual.ColorVisuals):
                mesh.visual = mesh.visual.to_color()
                if mesh.visual.vertex_colors.ndim == 1:
                    mesh.visual.vertex_colors = \
                        mesh.visual.vertex_colors[None].repeat(
                            mesh.vertices.shape[0], axis=0
                        )

            # If color is not specified in mesh file,
            # use information specified in URDF.
            if (
                isinstance(mesh.visual, trimesh.visual.ColorVisuals)
                and (mesh.visual.face_colors
                     == trimesh.visual.DEFAULT_COLOR).all()
                and visual.material
                and visual.material.color is not None
            ):
                mesh.visual.face_colors = visual.material.color

            mesh.apply_transform(visual.origin)
            if authored_normals is not None:
                mesh.vertex_normals = _transform_vertex_normals(
                    authored_normals, visual.origin)
            meshes.append(mesh)
        return meshes

    def load_urdf_from_robot_description(
            self, param_name='/robot_description',
            include_mimic_joints=True, timeout_seconds=10):

        """Load URDF from ROS parameter server and initialize the model.

        Waits until the specified ROS parameter is available, reads the URDF
        content, saves it to a temporary file, and then loads it using
        `load_urdf_file`. Supports both ROS1 and ROS2.

        Parameters
        ----------
        param_name : str, optional
            The name of the ROS parameter containing the URDF XML string.
            Defaults to '/robot_description'.
        include_mimic_joints : bool, optional
            If True, mimic joints are included in the `self.joint_list`.
            Passed directly to `load_urdf_file`.
        timeout_seconds : int, optional
            Timeout to load urdf from robot_description. (ROS1 only)
        """
        ros_version = os.environ.get('ROS_VERSION', '1')

        if ros_version == '2':
            try:
                self._load_urdf_from_ros2(param_name, include_mimic_joints)
                return
            except ImportError:
                logger.warning("rclpy not available for ROS2, falling back to ROS1 method")

        try:
            self._load_urdf_from_ros1(param_name, include_mimic_joints, timeout_seconds)
        except ImportError:
            raise RuntimeError("Neither rclpy (ROS2) nor rospy (ROS1) is available. "
                               "Please ensure ROS is properly installed and sourced.")

    def _load_urdf_from_ros2(self, param_name, include_mimic_joints):
        """Load URDF from ROS2 parameter server with security and dynamic node discovery."""
        import rclpy
        from rclpy.node import Node

        if not rclpy.ok():
            rclpy.init()

        node = Node('urdf_loader_node_for_skrobot')

        try:
            urdf = self._discover_and_fetch_urdf_ros2(node, param_name)
            self._load_urdf_from_string_secure(urdf, include_mimic_joints)
        finally:
            # Always destroy the node to prevent resource leaks
            logger.debug("Destroying temporary ROS2 node")
            node.destroy_node()

    def _discover_and_fetch_urdf_ros2(self, node, param_name):
        """Discover nodes and fetch URDF parameter from ROS2."""

        # Get available services to find nodes with get_parameters service
        available_services = node.get_service_names_and_types()
        get_param_services = [svc[0] for svc in available_services if 'get_parameters' in svc[0]]
        logger.debug("Available get_parameters services: %s", get_param_services)

        # Extract node names from service names (dynamic discovery)
        candidate_nodes = []
        for service in get_param_services:
            if service.endswith('/get_parameters'):
                node_name = service[:-len('/get_parameters')]
                if node_name != f'/{node.get_name()}':  # Skip our own node
                    candidate_nodes.append(node_name)

        logger.info("Searching for URDF parameter in nodes: %s", candidate_nodes)

        # Clean parameter name (remove leading slash for ROS2)
        clean_param_name = param_name.lstrip('/')

        for target_node in candidate_nodes:
            try:
                urdf = self._fetch_parameter_from_node(node, target_node, clean_param_name)
                if urdf:
                    logger.info("Successfully got URDF parameter from node: %s", target_node)
                    return urdf
            except Exception as e:
                logger.debug("Failed to get parameter from %s: %s", target_node, e)
                continue

        raise RuntimeError("Could not find parameter '%s' in any ROS2 node. "
                           "Available nodes: %s" % (param_name, candidate_nodes))

    def _fetch_parameter_from_node(self, node, target_node, clean_param_name):
        """Fetch a specific parameter from a target node."""
        from rcl_interfaces.srv import GetParameters
        import rclpy

        service_name = f'{target_node}/get_parameters'
        logger.debug("Trying to get parameter from node: %s", target_node)

        # Try 1: Create client and wait for service
        try:
            client = node.create_client(GetParameters, service_name)
            if not client.wait_for_service(timeout_sec=2.0):
                logger.debug("Service not available: %s", service_name)
                return None
        except Exception as e:
            logger.debug("Failed to create client for %s: %s", service_name, e)
            return None

        # Try 2: Call service and get response
        try:
            request = GetParameters.Request()
            request.names = [clean_param_name]
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        except Exception as e:
            logger.debug("Failed to call service %s: %s", service_name, e)
            return None

        # Try 3: Process response
        try:
            if future.result() is None:
                return None

            response = future.result()
            if not (response.values and len(response.values) > 0):
                return None

            param_value = response.values[0]
            logger.debug("Parameter type: %s, string value length: %s",
                         param_value.type,
                         len(param_value.string_value) if param_value.string_value else 0)

            # Parameter type 4 corresponds to PARAMETER_STRING in ROS2
            if (param_value.type == 4 and
                param_value.string_value):
                return param_value.string_value

        except Exception as e:
            logger.debug("Failed to process response from %s: %s", service_name, e)

        return None

    def _load_urdf_from_string_secure(self, urdf_string, include_mimic_joints):
        """Load URDF from string using secure temporary file handling."""
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         delete=False, suffix=".urdf") as f:
            f.write(urdf_string)
            tmp_path = f.name

        try:
            self.load_urdf_file(file_obj=tmp_path, include_mimic_joints=include_mimic_joints)
        finally:
            try:
                os.remove(tmp_path)
            except OSError as e:
                logger.warning("Failed to remove temporary file %s: %s", tmp_path, e)

    def _load_urdf_from_ros1(self, param_name, include_mimic_joints, timeout_seconds):
        """Load URDF from ROS1 parameter server with security and timeout handling."""
        import rospy

        # Initialize rospy if not already initialized
        if rospy.rostime._rostime_initialized is False:
            rospy.init_node('urdf_loader_node_for_skrobot', anonymous=True)
            logger.info("Initialized temporary ROS1 node")

        urdf = self._fetch_urdf_with_timeout_ros1(param_name, timeout_seconds)
        self._load_urdf_from_string_secure(urdf, include_mimic_joints)

    def _fetch_urdf_with_timeout_ros1(self, param_name, timeout_seconds=10):
        """Fetch URDF parameter from ROS1 with timeout."""
        import rospy

        rate = rospy.Rate(1)
        for attempt in range(timeout_seconds):
            if rospy.is_shutdown():
                raise RuntimeError("ROS was shut down")

            urdf = rospy.get_param(param_name, None)
            if urdf is not None:
                return urdf

            logger.warning("Waiting for ROS parameter '%s'... (attempt %d/%d)",
                           param_name, attempt + 1, timeout_seconds)
            rate.sleep()

        raise RuntimeError("Timeout: Could not find ROS parameter '%s' after %d seconds" %
                           (param_name, timeout_seconds))

    @staticmethod
    def from_robot_description(param_name='/robot_description',
                               include_mimic_joints=True):
        """Load URDF from ROS parameter server.

        Supports both ROS1 and ROS2 based on the ROS_VERSION environment variable.

        Parameters
        ----------
        param_name : str
            Parameter name in the parameter server.
        include_mimic_joints : bool, optional
            If True, mimic joints are included in the resulting
            `RobotModel`'s `joint_list`.
        mesh_cache : bool, optional
            Load the meshes through the process-wide mesh cache (True, the
            default), or read them without adding them to it. See
            :meth:`load_urdf_file`.

        Returns
        -------
        RobotModel
            Robot model loaded from URDF.
        """
        robot_model = RobotModel()
        robot_model.load_urdf_from_robot_description(
            param_name,
            include_mimic_joints=include_mimic_joints)
        return robot_model

    @staticmethod
    def from_urdf(urdf_input, include_mimic_joints=True, mesh_cache=True):
        """Load URDF from a string or a file path.

        Automatically detects if the input is a URDF string or a file path.

        Parameters
        ----------
        urdf_input : str
            Either the URDF model description as a string, or the path to a
            URDF file.
        include_mimic_joints : bool, optional
            If True, mimic joints are included in the resulting
            `RobotModel`'s `joint_list`.

        Returns
        -------
        RobotModel
            Robot model loaded from the URDF.
        """
        robot_model = RobotModel()
        if os.path.isfile(urdf_input):
            try:
                # 'rb': a URDF is XML and declares its own encoding, so
                # let the parser decode it rather than the platform default.
                with open(urdf_input, 'rb') as f:
                    robot_model.load_urdf_file(
                        file_obj=f, include_mimic_joints=include_mimic_joints,
                        mesh_cache=mesh_cache)
            except Exception as e:
                logger.error("Failed to load URDF from file: %s. Error: %s", urdf_input, e)
                logger.error("Attempting to load as URDF string instead.")
                robot_model.load_urdf(
                    urdf_input, include_mimic_joints=include_mimic_joints,
                    mesh_cache=mesh_cache)
        else:
            robot_model.load_urdf(urdf_input,
                                  include_mimic_joints=include_mimic_joints,
                                  mesh_cache=mesh_cache)
        return robot_model

    def load_urdf(self, urdf, include_mimic_joints=True, mesh_cache=True):
        is_python3 = sys.version_info.major > 2
        f = io.StringIO()
        if is_python3:
            f.write(str(urdf))
        else:
            f.write(urdf.decode('utf-8'))
        f.seek(0)
        f.name = "dummy"
        self.load_urdf_file(file_obj=f,
                            include_mimic_joints=include_mimic_joints,
                            mesh_cache=mesh_cache)

    def load_urdf_file(self, file_obj, include_mimic_joints=True,
                       mesh_cache=True):
        """Load robot model from URDF file.

        This method parses a URDF file, creates the corresponding
        link and joint objects, and sets up the robot's kinematic tree
        structure. It also loads visual and collision meshes.

        Parameters
        ----------
        file_obj : str or file-like object
            Path to the URDF file or a file-like object containing URDF data.
            A file object is parsed from its undecoded bytes where possible,
            so the URDF's own encoding declaration decides how it is read
            rather than the platform default encoding.
        include_mimic_joints : bool, optional
            If True, mimic joints are included in the `self.joint_list`.
            If False, mimic joints are excluded from `self.joint_list`,
            although their mimic definitions are still processed and applied
            to the joints they mimic.
        mesh_cache : bool, optional
            If True (the default), meshes are loaded under
            :func:`skrobot.utils.urdf.enable_mesh_cache`: a file already in
            the process-wide mesh cache is not read again, and every file
            read is kept there. If False, the meshes are read from their
            files and the cache is neither used nor grown, so a process
            that loads many one-off URDFs does not keep their meshes. See
            also :func:`skrobot.utils.urdf.clear_mesh_cache` and
            :func:`skrobot.utils.urdf.set_mesh_cache_max_size`.
        """
        if isinstance(file_obj, str):
            self.urdf_path = file_obj
        else:
            self.urdf_path = getattr(file_obj, 'name', None)
        if mesh_cache:
            with enable_mesh_cache():
                self.urdf_robot_model = URDF.load(file_obj=file_obj)
        else:
            self.urdf_robot_model = URDF.load(file_obj=file_obj)
        self.name = self.urdf_robot_model.name
        if self.urdf_robot_model.base_link is None:
            logger.error('URDF must have a base link defined.')
            root_link = None
        else:
            root_link = self.urdf_robot_model.base_link

        links = []
        for urdf_link in self.urdf_robot_model.links:
            link = Link(name=urdf_link.name)
            link.collision_mesh = urdf_link.collision_mesh
            link.visual_mesh = self._meshes_from_urdf_visuals(
                urdf_link.visuals)
            links.append(link)
        link_maps = {l.name: l for l in links}

        joint_list = []
        whole_joint_list = []
        mimic_joint_names = {j.name for j in self.urdf_robot_model.joints
                             if j.mimic is not None}

        for j in self.urdf_robot_model.joints:
            if j.parent not in link_maps or j.child not in link_maps:
                logger.warning(
                    'Joint %s has invalid parent or child link. '
                    'Skipping this joint.', j.name)
                continue
            if j.limit is None:
                j.limit = urdf.JointLimit(0, 0)
            if j.axis is None:
                j.axis = 'z'
            if j.joint_type == 'fixed':
                joint = FixedJoint(
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child])
            elif j.joint_type == 'revolute':
                # For mimic joints, set a default velocity if not specified to avoid warnings
                velocity = j.limit.velocity
                if j.mimic is not None and velocity <= 0:
                    velocity = np.deg2rad(5)  # Default velocity for mimic joints
                joint = RotationalJoint(
                    axis=j.axis,
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child],
                    min_angle=j.limit.lower,
                    max_angle=j.limit.upper,
                    max_joint_torque=j.limit.effort,
                    max_joint_velocity=velocity)
            elif j.joint_type == 'continuous':
                # For mimic joints, set a default velocity if not specified to avoid warnings
                velocity = j.limit.velocity
                if j.mimic is not None and velocity <= 0:
                    velocity = np.deg2rad(5)  # Default velocity for mimic joints
                joint = RotationalJoint(
                    axis=j.axis,
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child],
                    min_angle=-np.inf,
                    max_angle=np.inf,
                    max_joint_torque=j.limit.effort,
                    max_joint_velocity=velocity)
            elif j.joint_type == 'prismatic':
                # http://wiki.ros.org/urdf/XML/joint
                # meters for prismatic joints
                # For mimic joints, set a default velocity if not specified to avoid warnings
                velocity = j.limit.velocity
                if j.mimic is not None and velocity <= 0:
                    velocity = np.pi / 4.0  # Default velocity for mimic joints
                joint = LinearJoint(
                    axis=j.axis,
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child],
                    min_angle=j.limit.lower,
                    max_angle=j.limit.upper,
                    max_joint_torque=j.limit.effort,
                    max_joint_velocity=velocity)
            elif j.joint_type == 'planar':
                # The URDF axis is the plane normal. A URDF <limit> holds
                # one lower/upper pair, which does not say which of the
                # two translations and the rotation it bounds, so the
                # joint is left unlimited.
                joint = PlanarJoint(
                    normal=j.axis,
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child])
            elif j.joint_type == 'floating':
                # 6-DoF; a URDF floating joint has no axis or limits.
                joint = FloatingJoint(
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child])
            else:
                # A type we do not know has no joint class here.
                # Attach the child rigidly at the joint origin so the
                # kinematic tree stays whole instead of leaving the
                # joint unbuilt.
                logger.warning(
                    "Joint '%s' has type '%s', which is not supported. "
                    'Treating it as a fixed joint, so its degrees of '
                    'freedom are not represented in this model.',
                    j.name, j.joint_type)
                joint = FixedJoint(
                    name=j.name,
                    parent_link=link_maps[j.parent],
                    child_link=link_maps[j.child])

            is_mimic = j.name in mimic_joint_names
            if not isinstance(joint, FixedJoint):
                if include_mimic_joints or not is_mimic:
                    joint_list.append(joint)
            whole_joint_list.append(joint)

            # TODO(make clear the difference between assoc and add_child_link)
            link_maps[j.parent].assoc(link_maps[j.child])
            link_maps[j.child].add_joint(joint)
            link_maps[j.child].add_parent_link(link_maps[j.parent])
            link_maps[j.parent].add_child_link(link_maps[j.child])

        for j in self.urdf_robot_model.joints:
            if j.parent not in link_maps or j.child not in link_maps:
                continue
            if j.origin is None:
                ypr = np.zeros(3, dtype=np.float32)
                xyz = np.zeros(3, dtype=np.float32)
            else:
                ypr = matrix2ypr(j.origin[:3, :3])
                xyz = j.origin[:3, 3]
            link_maps[j.child].newcoords(ypr,
                                         xyz)
            # TODO(fix automatically update default_coords)
            link_maps[j.child].joint.default_coords = Coordinates(
                pos=link_maps[j.child].translation,
                rot=link_maps[j.child].rotation)

        # Load mass properties from URDF
        for urdf_link in self.urdf_robot_model.links:
            link = link_maps[urdf_link.name]
            if urdf_link.inertial is not None:
                # Mass in kg (URDF stores in kg)
                link.mass = urdf_link.inertial.mass

                # Center of mass in meters (URDF stores in meters)
                if urdf_link.inertial.origin is not None:
                    link.centroid = urdf_link.inertial.origin[:3, 3]
                else:
                    link.centroid = np.zeros(3)

                # Inertia tensor in kg*m^2 (URDF stores in kg*m^2)
                inertia = urdf_link.inertial.inertia
                if hasattr(inertia, 'ixx'):
                    # Individual components
                    link.inertia_tensor = np.array([
                        [inertia.ixx, inertia.ixy, inertia.ixz],
                        [inertia.ixy, inertia.iyy, inertia.iyz],
                        [inertia.ixz, inertia.iyz, inertia.izz]
                    ])
                elif isinstance(inertia, np.ndarray) and inertia.shape == (3, 3):
                    # Already a 3x3 matrix
                    link.inertia_tensor = inertia
                elif isinstance(inertia, np.ndarray) and inertia.shape == (6,):
                    # Vector format [ixx, iyy, izz, ixy, ixz, iyz]
                    link.inertia_tensor = np.array([
                        [inertia[0], inertia[3], inertia[4]],
                        [inertia[3], inertia[1], inertia[5]],
                        [inertia[4], inertia[5], inertia[2]]
                    ])
                else:
                    # Default fallback
                    link.inertia_tensor = np.eye(3) * 0.001

                # URDF gives it in the inertial frame, turned by rpy
                if urdf_link.inertial.origin is not None:
                    rot = urdf_link.inertial.origin[:3, :3]
                    link.inertia_tensor = rot @ link.inertia_tensor @ rot.T
            else:
                # A URDF link without <inertial> has no mass
                link.mass = 0.0
                link.centroid = np.zeros(3)
                link.inertia_tensor = np.zeros((3, 3))

        # TODO(duplicate of __init__)
        self.link_list = links
        self.joint_list = joint_list

        self.joint_names = []
        for joint in self.joint_list:
            self.joint_names.append(joint.name)

        for link in self.link_list:
            self.__dict__[link.name] = link
        for joint in whole_joint_list:
            self.__dict__[joint.name] = joint
        if root_link is None:
            self.root_link = None
        else:
            # Look the link up among the links. URDF keeps link and joint
            # names in separate namespaces, so a joint may share the base
            # link's name and overwrite it in ``__dict__`` just above.
            self.root_link = link_maps[root_link.name]
            self.assoc(self.root_link)

        # Add hook of mimic joint.
        for j in self.urdf_robot_model.joints:
            if j.mimic is None:
                continue
            joint_a = self.__dict__[j.mimic.joint]
            joint_b = self.__dict__[j.name]
            multiplier = j.mimic.multiplier
            offset = j.mimic.offset
            joint_a.register_mimic_joint(joint_b, multiplier, offset)
            # Set mimic attribute on the mimic joint for batch IK support
            joint_b.mimic = {
                'joint': joint_a,
                'multiplier': multiplier,
                'offset': offset
            }

        self._relevance_predicate_table = \
            self._compute_relevance_predicate_table()
        # Some models do not include 0 degrees within the valid joint limits,
        # so we call `init_pose` to round joint angles within the
        # limits internally.
        self.init_pose()

    def move_end_pos(self, pos, wrt='local', *args, **kwargs):
        pos = np.array(pos, dtype=np.float64)
        return self.inverse_kinematics(
            self.end_coords.copy_worldcoords().translate(pos, wrt),
            move_target=self.end_coords,
            *args, **kwargs)

    def move_end_rot(self, angle, axis, wrt='local', *args, **kwargs):
        rotation_mask = kwargs.pop('rotation_mask', True)
        return self.inverse_kinematics(
            self.end_coords.copy_worldcoords().rotate(angle, axis, wrt),
            move_target=self.end_coords,
            rotation_mask=rotation_mask,
            *args, **kwargs)

    def fix_leg_to_coords(self, fix_coords, leg='both', mid=0.5):
        """Fix robot's legs to a coords

        In the Following codes, leged robot is assumed.

        Parameters
        ----------
        fix_coords : Coordinates
            target coordinate
        leg : string
            ['both', 'rleg', 'rleg', 'left', 'right']
        mid : float
            ratio of legs coord.
        """
        if not any(self.legs):
            return None
        if leg == 'left' or leg == 'lleg':
            support_coords = self.lleg.end_coords.copy_worldcoords()
        elif leg == 'right' or leg == 'rleg':
            support_coords = self.rleg.end_coords.copy_worldcoords()
        else:
            support_coords = self.lleg.end_coords.copy_worldcoords()\
                .interpolate(
                    self.rleg.end_coords.copy_worldcoords(), mid)
        tmp_coords = fix_coords.copy_worldcoords()
        move_coords = support_coords.transformation(self)
        tmp_coords.transform(move_coords, 'local')
        self.newcoords(tmp_coords)
        self.worldcoords()
        return tmp_coords

    @property
    def rarm(self):
        raise NotImplementedError

    @property
    def larm(self):
        raise NotImplementedError

    @property
    def rleg(self):
        raise NotImplementedError

    @property
    def lleg(self):
        raise NotImplementedError

    def _angle_vector_limits(self, attr):
        """Per-entry ``attr`` limits, laid out as :meth:`angle_vector`."""
        slots = _angle_vector_slots(self.joint_list)
        values = np.empty(slots[-1][2] if slots else 0, dtype=np.float64)
        for joint, start, stop in slots:
            values[start:stop] = getattr(joint, attr)
        return values

    @property
    def joint_min_angles(self):
        return self._angle_vector_limits('min_angle')

    @property
    def joint_max_angles(self):
        return self._angle_vector_limits('max_angle')

    def inverse_kinematics(
            self,
            target_coords,
            move_target=None,
            link_list=None,
            joint_list=None,
            **kwargs):
        """Solve inverse kinematics.

        solve inverse kinematics, move move-target to target-coords look-at-
        target supports t, nil, float-vector, coords, list of float-vector, list
        of coords link-list is set by default based on move-target -> root link
        link-list.

        The solve starts from the model's current joint angles, so the current
        posture is effectively part of the input: it can determine whether the
        solve converges and which IK branch is selected. When a solve fails, or
        when you want a repeatable branch, set the model to a known reference
        posture (for example, ``reset_pose``) before calling this method. For
        automatic retries from perturbed seeds, use
        :meth:`batch_inverse_kinematics`.

        ``joint_list`` is an alternative to ``link_list`` that names the
        joints to actuate directly (see the base ``inverse_kinematics``);
        the two are mutually exclusive.  When ``joint_list`` is given the
        default ``move_target -> root`` ``link_list`` is not inferred.

        See Also
        --------
        batch_inverse_kinematics
            Batch/retrying IK with configurable initial seeds.
        """
        if move_target is None:
            move_target = self._default_move_target('inverse_kinematics')
        if link_list is None and joint_list is None:
            if not isinstance(move_target, list):
                link_list = self.link_lists(move_target.parent)
            else:
                link_list = list(
                    map(lambda mt: self.link_lists(mt.parent),
                        move_target))

        target_coords = listify(target_coords)
        return super(RobotModel, self).inverse_kinematics(
            target_coords, move_target=move_target,
            link_list=link_list,
            joint_list=joint_list,
            **kwargs)

    def batch_inverse_kinematics(
            self,
            target_coords,
            move_target=None,
            link_list=None,
            position_mask=None,
            rotation_mask=None,
            rotation_mirror=None,
            stop=100,
            thre=0.001,
            rthre=np.deg2rad(1.0),
            initial_angles="current",
            alpha=1.0,
            attempts_per_pose=1,
            random_initial_range=0.2,
            translation_tolerance=None,
            rotation_tolerance=None,
            backend=None,
            use_base=False,
            base_weight=None,
            joint_list=None,
            invariant_joint_list=None,
            select_closest_to_initial=True,
            joint_weights=None,
            retry_seed='current',
            **kwargs):
        """Solve batch inverse kinematics for multiple target poses.

        This method efficiently processes multiple target poses in parallel,
        providing significant performance improvements over sequential IK solving.
        Compared with :meth:`inverse_kinematics`, this is the retrying
        counterpart and can retry each pose from perturbed initial seeds via
        ``attempts_per_pose`` and ``random_initial_range``.

        Parameters
        ----------
        target_coords : Union[np.ndarray, List[Coordinates]]
            Target poses as numpy array in shape (batch_size, 6) where each row is
            [x, y, z, roll, pitch, yaw] or (batch_size, 7) where quaternion is included
            [x, y, z, qx, qy, qz, qw], or list of Coordinates objects
        move_target : Optional
            Target link or end-effector. If None, uses self.end_coords
        link_list : Optional[List]
            (Legacy) List of links from root to target; each link's
            ``link.joint`` is actuated.  Equivalent to ``joint_list`` (the
            recommended spelling).  If None, automatically computed from
            move_target. A planar or floating joint among them is solved
            for as its single-DoF components, in its entries of the
            returned angle vectors; with ``initial_angles`` given as an
            array or ``joint_weights`` by name, each component counts as
            one joint, named ``<joint name>__<k>``.
        position_mask : str, bool, list, numpy.ndarray, or None
            Specifies which position axes to CONSTRAIN.
            - True: constrain all axes (default)
            - False/None: no constraint
            - 'z': constrain z-axis only
            - 'xy': constrain x,y axes
            - [1, 1, 0]: direct specification (constrain x,y)
        rotation_mask : str, bool, list, numpy.ndarray, or None
            Specifies which rotation axes to CONSTRAIN.
            Same format as position_mask.
        joint_list : list[skrobot.model.Joint] or list[list] or None
            (Recommended) Joints to actuate -- the most direct way to
            express "which joints move" (same semantics as
            :meth:`inverse_kinematics`).  Mutually exclusive with
            ``link_list``.
        invariant_joint_list : list[skrobot.model.Joint] or None
            Joints to hold fixed during the solve.  The actuated (variant)
            joints become the resolved chain minus these.  Raises
            ``ValueError`` if it would remove every actuated joint (unless
            ``use_base`` supplies base DoFs).
        rotation_mirror : str or None
            Mirror axis ('x', 'y', 'z') for allowing
            180-degree rotations around the specified axis.
        stop : int
            Maximum number of iterations
        thre : float
            Position error threshold in meters
        rthre : float
            Rotation error threshold in radians
        initial_angles : Optional[Union[np.ndarray, str]]
            Initial joint angles. Can be:
            - "current": Use current robot joint angles for all poses (default)
            - None or "random": Use random initial angles
            - np.ndarray of shape (batch_size, ndof): Use provided initial angles
            Note: When attempts_per_pose > 1, defaults to "random" for better exploration
        alpha : float
            Step size for gradient descent (0 < alpha <= 1)
        attempts_per_pose : int
            Number of attempts per target (default 1, so a solve depends
            on nothing but its seed). Above 1, attempt 0 still starts from
            the seed and ``retry_seed`` says where the rest start; the
            result then depends on the random state, since which retry
            wins is drawn.
        random_initial_range : float
            Width of a retry's draw, as a fraction of each joint's span
            (0.0-1.0, default 0.2). Only used when ``attempts_per_pose``
            is greater than 1.
        retry_seed : str
            Where the retries start from when ``attempts_per_pose`` is
            greater than 1. 'current' (default) draws them around the pose
            the solve started from, so every candidate stays in that
            region of configuration space; with
            ``select_closest_to_initial`` that yields several nearby
            solutions and returns the nearest, which is what keeps a
            servo loop from jumping between arm configurations. 'random'
            draws them from the middle of each joint's range instead,
            which explores the whole arm and is what you want when
            hunting for any reachable configuration at all; pair it with
            ``random_initial_range=0.7`` for the behaviour retries used to
            have. Attempt 0 is the seed itself either way.
        translation_tolerance : list or None
            Per-axis position tolerance from target as [x_tol, y_tol, z_tol]
            in meters. If error on an axis is within tolerance, it's treated
            as reached. Use None for no tolerance on an axis.
        rotation_tolerance : list or None
            Per-axis rotation tolerance from target as
            [roll_tol, pitch_tol, yaw_tol] in radians. If error on an axis
            is within tolerance, it's treated as reached.
        backend : str or None
            Backend solver to use ('numpy' or 'jax'). Default is None,
            which auto-selects JAX if available, otherwise falls back to NumPy.
            JAX backend provides faster computation through JIT compilation.
        select_closest_to_initial : bool
            How to pick between attempts when ``attempts_per_pose`` is
            greater than 1. True (default) keeps the attempt seeded from
            the current pose whenever it solved, and otherwise takes the
            solved attempt nearest that seed, so the arm does not swing to
            a far branch just because a random restart landed a fraction of
            a millimetre closer. False takes the smallest error whatever it
            costs in motion. No effect with a single attempt, or when the
            seeds are random.
        joint_weights : dict, sequence, or None
            How freely each joint may take up the motion. Either a mapping
            from joint (or joint name) to weight, everything left out
            defaulting to 1.0, or one weight per moved joint in chain
            order. Above 1 the joint moves more, below 1 it is held back
            and the rest of the chain absorbs the task instead, which is
            the way to stop a wrist resolving redundancy by spinning.
            Strictly positive. None (default) weights every joint the same.
        **kwargs : dict
            Additional keyword arguments

        Returns
        -------
        BatchIKResult
            A tuple subclass. Read it through its attributes, which are
            named the same whatever options the solve used:

            - ``solutions``: list of joint angle solutions (each an ndarray matching self.angle_vector())
            - ``success_flags``: list of bools, whether each pose was solved
            - ``base_poses``: list of per-pose base poses, or ``None`` when ``use_base`` was not used
            - ``attempts``: every attempt the solve ran, see :class:`BatchIKAttempts`
            - ``attempt_counts``: always ``[attempts_per_pose] * n_poses``, kept for backwards compatibility

            Unpacking still yields the historical tuple --
            ``(solutions, success_flags, attempt_counts)``, or
            ``(solutions, base_poses, success_flags, attempt_counts)``
            with ``use_base`` -- so existing callers keep working. New code
            should use the attributes: they do not move when ``use_base``
            shifts the tuple.

        See Also
        --------
        inverse_kinematics : Solve a single pose, always seeded from the
            model's current joint angles.

        Examples
        --------
        >>> import numpy as np
        >>> robot = Fetch()
        >>> robot.reset_pose()
        >>>
        >>> # Multiple target poses
        >>> target_poses = np.array([
        ...     [0.8, -0.3, 0.8, 0.0, np.deg2rad(30), np.deg2rad(-30)],
        ...     [0.7, -0.2, 0.9, 0.0, np.deg2rad(45), np.deg2rad(-15)],
        ... ])
        >>> result = robot.batch_inverse_kinematics(target_poses)
        >>>
        >>> # Apply first successful solution
        >>> for solution, success in zip(result.solutions,
        ...                              result.success_flags):
        ...     if success:
        ...         robot.angle_vector(solution)
        ...         break
        >>>
        >>> # Alternative configurations that also reached pose 0
        >>> attempts = robot.batch_inverse_kinematics(
        ...     target_poses, attempts_per_pose=20).attempts
        >>> reached = attempts.angle_vectors[0][attempts.success[0]]
        """
        _check_batch_ik_kwargs(kwargs)

        # Handle legacy parameters for backwards compatibility
        if 'translation_axis' in kwargs:
            if position_mask is None:
                position_mask, _ = convert_legacy_axis_to_mask(
                    kwargs.pop('translation_axis'))
            else:
                kwargs.pop('translation_axis')
        if 'rotation_axis' in kwargs:
            if rotation_mask is None:
                rotation_mask, mirror = convert_legacy_axis_to_mask(
                    kwargs.pop('rotation_axis'))
                if mirror is not None and rotation_mirror is None:
                    rotation_mirror = mirror
            else:
                kwargs.pop('rotation_axis')

        # Resolve mask parameters
        position_mask, rotation_mask, rotation_mirror = self._resolve_mask_params(
            position_mask, rotation_mask, rotation_mirror)

        # API parity with inverse_kinematics: accept joint_list as an
        # alternative spelling of link_list, and invariant_joint_list to hold
        # joints fixed.  The batch backend consumes link_list, so resolve both
        # into a link_list here (the backend then drops the invariant joints
        # from its FK joint set, holding them at their current angle).
        link_list = self._resolve_link_list_arg(link_list, joint_list)
        if invariant_joint_list:
            if link_list is None:
                # Materialise the default move_target -> root chain (the same
                # derivation the use_base branch and the impl use) so the
                # invariant joints can be subtracted from a concrete list.
                resolved_mt = (self.end_coords if move_target is None
                               else move_target)
                if isinstance(resolved_mt, list):
                    link_list = [self.link_lists(mt.parent)
                                 for mt in resolved_mt]
                else:
                    link_list = self.link_lists(resolved_mt.parent)
            link_list = self._apply_invariant_joint_list(
                link_list, invariant_joint_list)
            if not use_base and self._actuated_dof(link_list) == 0:
                raise ValueError(
                    'batch_inverse_kinematics has no actuated joints to '
                    'solve: the joint_list/link_list is empty or every joint '
                    'was made invariant.')

        # Fullbody IK via a virtual base joint chain. When set, returns a
        # 4-tuple (angle_vectors, base_poses, success_flags, attempts).
        _base_state = None
        if use_base:
            if link_list is None:
                # Need move_target to derive the default link_list; fall
                # through to impl which handles that case.
                resolved_mt = (self.end_coords if move_target is None
                               else move_target)
                if isinstance(resolved_mt, list):
                    link_list = [self.link_lists(mt.parent)
                                 for mt in resolved_mt]
                else:
                    link_list = self.link_lists(resolved_mt.parent)
            _base_state = self._attach_batch_virtual_base_chain(
                use_base, link_list)
            link_list = _base_state['link_list']
        elif base_weight is not None:
            warnings.warn(
                'base_weight is ignored when use_base is False',
                RuntimeWarning)
        # A planar / floating joint in the chain is solved as the
        # single-DoF joints it is made of (see _batch_ik_split).
        _split_state = None
        try:
            if link_list is None:
                resolved_mt = (
                    self._default_move_target('batch_inverse_kinematics')
                    if move_target is None else move_target)
                if isinstance(resolved_mt, list):
                    link_list = [self.link_lists(mt.parent)
                                 for mt in resolved_mt]
                else:
                    link_list = self.link_lists(resolved_mt.parent)
            nested = len(link_list) > 0 and isinstance(link_list[0], list)
            link_lists = link_list if nested else [link_list]
            if has_multi_dof_joint(link_lists):
                _split_state = split_multi_dof_joints(self, link_lists)
                link_list = (_split_state['link_lists'] if nested
                             else _split_state['link_lists'][0])
            result = self._batch_inverse_kinematics_impl(
                target_coords, move_target, link_list,
                rotation_mask, position_mask, rotation_mirror, stop, thre,
                rthre, initial_angles, alpha, attempts_per_pose,
                random_initial_range, translation_tolerance,
                rotation_tolerance, backend=backend,
                select_closest_to_initial=select_closest_to_initial,
                joint_weights=joint_weights,
                retry_seed=retry_seed,
                _base_state=_base_state,
                _split_state=_split_state,
                base_weight=base_weight,
                **kwargs)
        finally:
            if _split_state is not None:
                restore_multi_dof_joints(_split_state)
            if _base_state is not None:
                self._detach_batch_virtual_base_chain(_base_state)
        return result

    def _batch_ik_av_index(self, split_state):
        """``{id(joint): angle-vector index}`` for the joints batch IK
        solves: the robot's single-DoF joints, and those a planar or
        floating joint was split into for the solve."""
        av_index = {id(joint): start for joint, start, stop
                    in _angle_vector_slots(self.joint_list)
                    if joint.joint_dof == 1}
        if split_state is not None:
            av_index.update(split_state['av_index'])
        return av_index

    @staticmethod
    def _batch_ik_chain(link_list, move_target):
        """The chain batch IK models for ``link_list``, and the joints it holds.

        The solver folds whatever lies between two links of its chain into
        one transform, taken when it is built. A fixed link in the chain
        therefore only adds a joint the solver would try to turn, and a
        mimic link left out freezes the linkage its joint drives. So the
        links from ``link_list[0]`` to ``move_target`` are walked: fixed
        links are dropped, and the mimic links of moved joints are put in.

        Parameters
        ----------
        link_list : list[skrobot.model.Link]
        move_target : skrobot.coordinates.CascadedCoords

        Returns
        -------
        chain : list[skrobot.model.Link]
            ``link_list`` itself when it is not one path towards
            ``move_target``.
        held : list[skrobot.model.Joint]
            The joints between the chain's links that it does not move.
            The solver holds them at their angles when it is built.
        """
        path = []
        link = move_target.parent
        while link is not None and link is not link_list[0]:
            path.append(link)
            link = getattr(link, 'parent_link', None)
        listed = set(id(lk) for lk in link_list)
        if link is None or not listed <= set(id(lk) for lk in path + [link]):
            _reject_multi_dof_joints(link_list)
            return list(link_list), []
        path.append(link)
        chain, held, moved = [], [], set()
        for link in reversed(path):
            joint = link.joint
            if joint is None or not joint.is_movable:
                continue
            mimic = getattr(joint, 'mimic', None)
            parent = mimic.get('joint') if isinstance(mimic, dict) else None
            if (parent is None and id(link) in listed) \
                    or (parent is not None and id(parent) in moved):
                chain.append(link)
                moved.add(id(joint))
            else:
                held.append(joint)
        if not chain:
            chain, held = list(link_list), []
        # The solver reads one value per link before it builds anything;
        # say which joint it cannot model instead of failing in numpy.
        _reject_multi_dof_joints(chain)
        return chain, held

    @staticmethod
    def _batch_ik_held_angles(held):
        return np.concatenate(
            [np.atleast_1d(j.joint_angle()) for j in held] + [np.zeros(0)])

    @staticmethod
    def _batch_ik_rebase(fk_params, base, positions, rotations,
                         position_mask):
        """World targets in the frame a solver was built in.

        The solver keeps the pose its chain's base had when it was built.
        With the base at ``base`` now, targets move by the same rigid
        transform, and so does the position mask, which is given along
        world axes.

        Returns
        -------
        tuple or None
            ``(positions, rotations, position_mask)``, or None when the
            moved mask is not along axes of the solver's frame (the solver
            must then be built for ``base``).
        """
        built = np.eye(4)
        built[:3, :3] = fk_params['base_rotation']
        built[:3, 3] = fk_params['base_position']
        move = built @ np.linalg.inv(base)
        if np.allclose(move, np.eye(4), rtol=0.0, atol=1e-12):
            return positions, rotations, position_mask
        rot = move[:3, :3]
        mask = np.asarray(position_mask)
        moved = rot @ np.diag(mask.astype(np.float64)) @ rot.T
        new_mask = np.round(np.diag(moved))
        if not np.allclose(moved, np.diag(new_mask), rtol=0.0, atol=1e-9):
            return None
        return (np.asarray(positions) @ rot.T + move[:3, 3],
                np.einsum('ij,njk->nik', rot, rotations),
                new_mask.astype(mask.dtype))

    def _batch_inverse_kinematics_impl(
            self, target_coords, move_target, link_list,
            rotation_mask, position_mask, rotation_mirror, stop, thre, rthre,
            initial_angles, alpha, attempts_per_pose, random_initial_range,
            translation_tolerance, rotation_tolerance, backend=None,
            select_closest_to_initial=True, joint_weights=None,
            retry_seed='random', **kwargs):
        """Internal implementation of batch inverse kinematics using backend solver."""
        from skrobot.kinematics.differentiable import create_batch_ik_solver

        # Fullbody IK state threaded from the public wrapper.
        _base_state = kwargs.pop('_base_state', None)
        _split_state = kwargs.pop('_split_state', None)
        _base_weight = kwargs.pop('base_weight', None)

        # Auto-select backend: prefer JAX if available, fallback to NumPy
        if backend is None:
            from skrobot.pycompat import HAS_JAX
            backend = 'jax' if HAS_JAX else 'numpy'

        # Auto-adjust initial_angles based on attempts_per_pose
        use_current_angles = True
        if isinstance(initial_angles, str) and initial_angles == "current" and attempts_per_pose > 1:
            use_current_angles = True  # First attempt uses current, rest are random
        elif initial_angles is None or (isinstance(initial_angles, str) and initial_angles == "random"):
            use_current_angles = False

        if move_target is None:
            move_target = self._default_move_target(
                'batch_inverse_kinematics')
        if link_list is None:
            if not isinstance(move_target, list):
                link_list = self.link_lists(move_target.parent)
            else:
                link_list = list(map(lambda mt: self.link_lists(mt.parent), move_target))

        # Detect multi-EE. Require BOTH inputs to be matching lists so that
        # legacy callers passing a single-element list-of-lists with a scalar
        # move_target still land on the single-EE path. Mismatched lists are
        # ambiguous and raise an explicit error instead of guessing.
        link_list_is_nested = (isinstance(link_list, list)
                               and len(link_list) > 0
                               and isinstance(link_list[0], list))
        move_target_is_list = isinstance(move_target, list)
        if link_list_is_nested and move_target_is_list \
                and len(move_target) == len(link_list):
            return self._batch_inverse_kinematics_multi_ee_impl(
                target_coords, move_target, link_list,
                rotation_mask, position_mask, rotation_mirror, stop, thre,
                rthre, initial_angles, alpha, attempts_per_pose,
                random_initial_range, translation_tolerance,
                rotation_tolerance, backend=backend,
                select_closest_to_initial=select_closest_to_initial,
                joint_weights=joint_weights,
                retry_seed=retry_seed,
                _base_state=_base_state, _split_state=_split_state,
                **kwargs)
        if link_list_is_nested and len(link_list) > 1:
            raise ValueError(
                "Ambiguous batch_inverse_kinematics inputs: link_list has {} "
                "sub-lists but move_target is not a matching list of that "
                "length. For multi-EE batch IK, pass move_target as a list "
                "of the same length as link_list.".format(len(link_list)))
        if link_list_is_nested:
            # Legacy shorthand: link_list=[[...]] with a scalar or 1-element
            # move_target means single-EE.
            link_list = link_list[0]
        if isinstance(move_target, list) and len(move_target) == 1:
            move_target = move_target[0]

        # Past the multi-EE dispatch above, so anything still here is an
        # option only that path accepts (task_weights, ...). Silently
        # dropping it would solve something other than what was asked for.
        if kwargs:
            raise TypeError(
                "batch_inverse_kinematics() got {} for a single "
                "end-effector solve; {} only accepted when move_target and "
                "link_list are matching lists (multi-EE)".format(
                    ', '.join(repr(k) for k in sorted(kwargs)),
                    'they are' if len(kwargs) > 1 else 'it is'))

        single_link_list, held_joints = self._batch_ik_chain(
            link_list, move_target)

        # Single move_target (multi-EE already handled above).
        single_move_target = move_target

        # Convert target_coords to positions (N, 3) and rotation matrices (N, 3, 3)
        if isinstance(target_coords, list) and all(isinstance(coord, Coordinates) for coord in target_coords):
            n_poses = len(target_coords)
            target_positions = np.array([coord.worldpos() for coord in target_coords])
            target_rotations = np.array([coord.worldrot() for coord in target_coords])
        elif isinstance(target_coords, np.ndarray):
            if target_coords.ndim != 2:
                raise ValueError(f"target_coords must be 2D array, got shape {target_coords.shape}")

            n_poses = target_coords.shape[0]

            if target_coords.shape[1] == 6:
                # 6D pose (x, y, z, roll, pitch, yaw)
                target_positions = target_coords[:, :3]
                rpy_roll_pitch_yaw = target_coords[:, 3:]
                quaternions_wxyz = np.array([rpy2quaternion(rpy) for rpy in rpy_roll_pitch_yaw])
                target_rotations = np.array([quaternion2matrix(q) for q in quaternions_wxyz])
            elif target_coords.shape[1] == 7:
                # 7D pose (x, y, z, qw, qx, qy, qz)
                target_positions = target_coords[:, :3]
                quaternions_wxyz = target_coords[:, 3:]
                target_rotations = np.array([quaternion2matrix(q) for q in quaternions_wxyz])
            else:
                raise ValueError(f"target_coords must have shape (batch, 6) or (batch, 7), got {target_coords.shape}")
        else:
            raise ValueError("target_coords must be numpy array or list of Coordinates objects")

        # Get joint information for the kinematic chain
        joint_list_without_fixed = self.joint_list_from_link_list(single_link_list, ignore_fixed_joint=True)

        # Map kinematic chain joints to full robot joint indices
        av_index = self._batch_ik_av_index(_split_state)
        joint_indices = []
        actual_joint_list = []
        for joint in joint_list_without_fixed:
            if id(joint) in av_index:
                joint_indices.append(av_index[id(joint)])
                actual_joint_list.append(joint)

        # Use actual joint list (excluding mimic joints) for ndof calculation
        ndof = calc_target_joint_dimension(actual_joint_list)

        # The backend solver expects initial angles for ALL joints in link_list
        # (i.e., n_joints from FK params, which is len(single_link_list))
        n_fk_joints = len(single_link_list)

        # Angles given per link of link_list as passed: carry them over to
        # the chain, which may have lost fixed links and gained mimic ones.
        if (isinstance(initial_angles, np.ndarray)
                and initial_angles.shape == (n_poses, len(link_list))
                and len(link_list) not in (ndof, n_fk_joints)):
            column = {id(link): i for i, link in enumerate(link_list)}
            chain_angles = np.array(
                [link.joint.joint_angle() for link in single_link_list])
            initial_angles_given = initial_angles
            initial_angles = np.tile(chain_angles, (n_poses, 1))
            for i, link in enumerate(single_link_list):
                if id(link) in column:
                    initial_angles[:, i] = \
                        initial_angles_given[:, column[id(link)]]

        # Prepare initial angles for backend solver
        # Solver expects shape (n_targets, n_fk_joints) for all joints in link_list
        if initial_angles is None or (isinstance(initial_angles, str) and initial_angles == "random"):
            # Random initialization - let backend handle it
            initial_angles_for_solver = None
        elif isinstance(initial_angles, str) and initial_angles == "current":
            # Use current robot configuration for all joints in link_list
            current_link_angles = np.array([link.joint.joint_angle() for link in single_link_list])
            initial_angles_for_solver = np.tile(current_link_angles, (n_poses, 1))
        elif isinstance(initial_angles, np.ndarray):
            if initial_angles.shape == (n_poses, ndof):
                # User provided angles for actual_joint_list, expand to link_list
                # Map from actual_joint_list space to link_list space
                initial_angles_for_solver = np.zeros((n_poses, n_fk_joints))
                link_joint_list = [link.joint for link in single_link_list]
                for i, joint in enumerate(actual_joint_list):
                    if joint in link_joint_list:
                        fk_idx = link_joint_list.index(joint)
                        for p in range(n_poses):
                            initial_angles_for_solver[p, fk_idx] = initial_angles[p, i]
            elif initial_angles.shape == (n_poses, n_fk_joints):
                # Already in the right shape
                initial_angles_for_solver = initial_angles.copy()
            else:
                raise ValueError(
                    f"initial_angles must have shape ({n_poses}, {ndof}) or ({n_poses}, {n_fk_joints}), "
                    f"got {initial_angles.shape}")
        else:
            raise ValueError(
                f"initial_angles must be None, 'random', 'current', or np.ndarray, got {type(initial_angles)}")

        # Create or retrieve cached backend solver. When use_base attaches
        # a virtual chain, the fresh Link/Joint objects give unique id()s
        # every call, so caching would accumulate stale entries without
        # ever hitting. Bypass the cache in that case.
        #
        # A cached solver holds the joints the chain does not move at their
        # angles when it was built, so it is built again once they have
        # moved. Its base pose is fixed in it too; when only the base has
        # moved since, the targets are moved into the frame it was built in.
        if _base_state is None and _split_state is None:
            cache_key = (
                tuple(id(link) for link in single_link_list),
                id(single_move_target),
                backend,
            )
            if not hasattr(self, '_batch_ik_solver_cache'):
                self._batch_ik_solver_cache = {}
            held_angles = self._batch_ik_held_angles(held_joints)
            cached = self._batch_ik_solver_cache.get(cache_key)
            if cached is None or not np.array_equal(cached[1], held_angles):
                cached = (create_batch_ik_solver(
                    self, single_link_list, single_move_target,
                    backend_name=backend), held_angles)
                self._batch_ik_solver_cache[cache_key] = cached
            solver = cached[0]
            base = single_link_list[0].parent
            rebased = self._batch_ik_rebase(
                solver.fk_params,
                np.eye(4) if base is None else base.worldcoords().T(),
                target_positions, target_rotations, position_mask)
            if rebased is None:
                solver = create_batch_ik_solver(
                    self, single_link_list, single_move_target,
                    backend_name=backend)
            else:
                target_positions, target_rotations, position_mask = rebased
        else:
            solver = create_batch_ik_solver(
                self, single_link_list, single_move_target,
                backend_name=backend)

        # Build solver kwargs based on backend
        solver_kwargs = dict(
            initial_angles=initial_angles_for_solver,
            max_iterations=stop,
            pos_threshold=thre,
            rot_threshold=rthre,
            position_mask=position_mask,
            rotation_mask=rotation_mask,
            rotation_mirror=rotation_mirror,
            translation_tolerance=translation_tolerance,
            rotation_tolerance=rotation_tolerance,
            attempts_per_pose=attempts_per_pose,
            random_initial_range=random_initial_range,
            retry_seed=retry_seed,
            use_current_angles=use_current_angles,
            select_closest_to_initial=(select_closest_to_initial
                                       and use_current_angles),
        )
        solver_kwargs['damping'] = 0.01

        # Per-opt-variable weights. The virtual chain joints are always
        # the leading non-mimic entries of link_list (see
        # _attach_batch_virtual_base_chain), so base_weight owns opt
        # indices 0..n_dof-1 and overrides anything asked for there.
        mimic_parents = np.asarray(solver.fk_params.get(
            'mimic_parent_indices', np.array([-1])))
        n_opt = solver.fk_params['n_joints'] - int(np.sum(mimic_parents >= 0))
        opt_names = [name for name, parent
                     in zip(solver.fk_params.get(
                         'joint_names', [None] * len(mimic_parents)),
                         mimic_parents)
                     if parent < 0]
        weight_vec = _resolve_joint_weights(joint_weights, opt_names, n_opt)
        if _base_state is not None and _base_weight is not None:
            n_dof = _base_state['n_dof']
            base_weight_vec = np.broadcast_to(
                np.asarray(_base_weight, dtype=np.float64),
                (n_dof,)).copy()
            if np.any(base_weight_vec <= 0):
                raise ValueError(
                    "base_weight must be strictly positive")
            if weight_vec is None:
                weight_vec = np.ones(n_opt, dtype=np.float64)
            weight_vec[:n_dof] = base_weight_vec
        if weight_vec is not None:
            solver_kwargs['joint_weights'] = weight_vec

        # Every attempt is solved regardless; asking for them costs only the
        # reshape (and, on JAX, a transfer the selection step already does).
        solver_kwargs['return_all_attempts'] = True
        solutions_array, success_array, errors_array, attempts_result = solver(
            target_positions,
            target_rotations,
            **solver_kwargs,
        )

        # Convert output to expected format (lists)
        solutions_np = np.asarray(solutions_array)
        success_np = np.asarray(success_array)

        # Expand solutions to full angle vector
        # The FK solver returns angles for ALL joints in link_list (including mimic)
        # We need to map only the non-mimic joints to the robot's full angle vector
        full_solutions = []
        full_av_org = self.angle_vector()

        # Create mapping from actual_joint_list to FK solution indices
        link_joint_list = [link.joint for link in single_link_list]
        fk_indices_for_actual_joints = []
        for joint in actual_joint_list:
            if joint in link_joint_list:
                fk_indices_for_actual_joints.append(link_joint_list.index(joint))

        for i in range(n_poses):
            solution = solutions_np[i]
            full_av = full_av_org.copy()
            for j, (robot_joint_idx, fk_idx) in enumerate(zip(joint_indices, fk_indices_for_actual_joints)):
                if fk_idx < len(solution):
                    full_av[robot_joint_idx] = solution[fk_idx]
            full_solutions.append(full_av)

        success_flags = [bool(s) for s in success_np]

        # Compute attempt counts (backend always uses all attempts, return attempts_per_pose)
        attempt_counts = [attempts_per_pose] * n_poses

        base_poses = None
        base_solution_indices = None
        use_base = None
        if _base_state is not None:
            # Virtual chain joints occupy the first n_dof positions of
            # single_link_list; their angles in the fk solution vector are
            # interpreted per use_base to synthesize the per-pose base pose.
            n_dof = _base_state['n_dof']
            use_base = _base_state['use_base']
            base_solution_indices = np.arange(n_dof, dtype=np.int64)
            base_poses = [
                self._virtual_chain_angles_to_base_pose(
                    solutions_np[i, :n_dof], use_base,
                    _base_state['base_frame'])
                for i in range(n_poses)
            ]

        attempts = BatchIKAttempts(
            attempts_result['solutions'],
            attempts_result['success'],
            attempts_result['errors'],
            full_av_org,
            joint_indices,
            fk_indices_for_actual_joints,
            use_base=use_base,
            base_solution_indices=base_solution_indices,
            base_frame=(None if _base_state is None
                        else _base_state['base_frame']))

        return BatchIKResult(full_solutions, success_flags, attempt_counts,
                             base_poses=base_poses, attempts=attempts)

    @staticmethod
    def _virtual_chain_angles_to_base_pose(joint_angles, use_base,
                                           base_frame=None):
        """Convert virtual-chain joint angles to a world-frame base pose.

        The decomposition in :meth:`_attach_batch_virtual_base_chain` means
        the per-DoF angles compose exactly like the corresponding
        :class:`PlanarJoint` / :class:`FloatingJoint` applied to
        ``default_coords = identity``.

        The angles move root_link from where it stood when the solve
        started, in its own frame. With ``base_frame`` (root_link's world
        pose at the start, and root_link in the robot's frame) the result
        is the robot's world pose, ready for ``robot.newcoords``; without
        it, the bare move.
        """
        move = RobotModel._virtual_chain_move(joint_angles, use_base)
        if base_frame is None:
            return move
        root0, root_in_robot = base_frame
        return root0.copy_worldcoords().transform(move).transform(
            root_in_robot.inverse_transformation())

    @staticmethod
    def _virtual_chain_move(joint_angles, use_base):
        if use_base == 'planar':
            x, y, yaw = float(joint_angles[0]), float(joint_angles[1]), float(
                joint_angles[2])
            cz, sz = np.cos(yaw), np.sin(yaw)
            rot = np.array(
                [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
            return Coordinates(pos=np.array([x, y, 0.0]), rot=rot)
        if use_base == '6dof':
            x, y, z = (float(joint_angles[0]), float(joint_angles[1]),
                       float(joint_angles[2]))
            rx, ry, rz = (float(joint_angles[3]), float(joint_angles[4]),
                          float(joint_angles[5]))
            cx, sx = np.cos(rx), np.sin(rx)
            cy, sy = np.cos(ry), np.sin(ry)
            cz, sz = np.cos(rz), np.sin(rz)
            Rx = np.array(
                [[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            Ry = np.array(
                [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            Rz = np.array(
                [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            return Coordinates(
                pos=np.array([x, y, z]), rot=Rx @ Ry @ Rz)
        raise ValueError(
            "Unknown use_base value %r" % (use_base,))

    @staticmethod
    def _multi_ee_targets_to_pos_rot(target_coords_for_task):
        """Convert one task's batch of targets to (pos, rot) arrays.

        Mirrors the conversion used for single-EE batch IK. Accepts:
        - list of Coordinates objects,
        - ``np.ndarray`` of shape ``(N, 6)`` (x, y, z, roll, pitch, yaw), or
        - ``np.ndarray`` of shape ``(N, 7)`` (x, y, z, qw, qx, qy, qz).
        """
        tc = target_coords_for_task
        if isinstance(tc, list) and all(isinstance(c, Coordinates) for c in tc):
            positions = np.array([c.worldpos() for c in tc])
            rotations = np.array([c.worldrot() for c in tc])
            return positions, rotations
        if isinstance(tc, np.ndarray):
            if tc.ndim != 2:
                raise ValueError(
                    "per-task target_coords must be 2D, got shape {}".format(
                        tc.shape))
            if tc.shape[1] == 6:
                positions = tc[:, :3]
                quats = np.array([rpy2quaternion(r) for r in tc[:, 3:]])
                rotations = np.array([quaternion2matrix(q) for q in quats])
                return positions, rotations
            if tc.shape[1] == 7:
                positions = tc[:, :3]
                rotations = np.array(
                    [quaternion2matrix(q) for q in tc[:, 3:]])
                return positions, rotations
            raise ValueError(
                "per-task target_coords must have shape (batch, 6) or "
                "(batch, 7), got {}".format(tc.shape))
        raise ValueError(
            "per-task target_coords must be numpy array or list of "
            "Coordinates objects")

    def _batch_inverse_kinematics_multi_ee_impl(
            self, target_coords, move_target, link_list,
            rotation_mask, position_mask, rotation_mirror, stop, thre, rthre,
            initial_angles, alpha, attempts_per_pose, random_initial_range,
            translation_tolerance, rotation_tolerance, backend=None,
            select_closest_to_initial=True, joint_weights=None,
            retry_seed='random', **kwargs):
        """Multi-end-effector batch IK.

        ``link_list`` is ``list[list[Link]]`` (one chain per task) and
        ``move_target`` is ``list[CascadedCoords]`` of the same length.
        ``target_coords`` must be a list of per-task batches (ndarray or list
        of Coordinates). All tasks must share the same batch size ``N``.

        Additional kwargs:
        - ``task_weights``: ``(n_tasks,)`` array-like of per-task weights
          applied to the stacked DLS residuals. Default: uniform 1.0.
        """
        from skrobot.kinematics.differentiable import create_batch_ik_solver

        _base_state = kwargs.pop('_base_state', None)
        _split_state = kwargs.pop('_split_state', None)
        _base_weight = kwargs.pop('base_weight', None)

        if backend is None:
            from skrobot.pycompat import HAS_JAX
            backend = 'jax' if HAS_JAX else 'numpy'
        elif backend not in ('numpy', 'jax'):
            warnings.warn(
                "Multi-EE batch IK supports backend='numpy' or 'jax'; "
                "falling back to 'numpy' from {!r}.".format(backend),
                RuntimeWarning)
            backend = 'numpy'

        n_tasks = len(link_list)
        if not isinstance(move_target, list) or len(move_target) != n_tasks:
            raise ValueError(
                "For multi-EE batch IK, move_target must be a list of length "
                "{}, got {}".format(
                    n_tasks,
                    type(move_target).__name__ + (
                        "(len={})".format(len(move_target))
                        if isinstance(move_target, list) else "")))
        if not isinstance(target_coords, list) or len(target_coords) != n_tasks:
            raise ValueError(
                "For multi-EE batch IK, target_coords must be a list of "
                "length {} (one batch per task)".format(n_tasks))

        target_positions_list = []
        target_rotations_list = []
        n_poses = None
        for t, tc in enumerate(target_coords):
            pos, rot = self._multi_ee_targets_to_pos_rot(tc)
            if n_poses is None:
                n_poses = pos.shape[0]
            elif pos.shape[0] != n_poses:
                raise ValueError(
                    "Inconsistent batch sizes across tasks: task 0 has {} "
                    "poses, task {} has {}".format(
                        n_poses, t, pos.shape[0]))
            target_positions_list.append(pos)
            target_rotations_list.append(rot)

        task_weights = kwargs.pop('task_weights', None)
        joint_limit_avoidance = float(
            kwargs.pop('joint_limit_avoidance', 0.0))
        if kwargs:
            raise TypeError(
                "batch_inverse_kinematics() got an unexpected keyword "
                "argument {}".format(
                    ', '.join(repr(k) for k in sorted(kwargs))))

        # Cached solver keyed by per-task link/move-target identities.
        # Bypass the cache when a virtual base chain is attached: its
        # fresh Link/Joint objects would poison the cache with one-shot
        # entries (id()s never match again).
        # The cached solver holds what its chains do not move (their bases
        # and the joints between their links) where it was when built, so
        # it is built again once any of that has moved.
        chains = [self._batch_ik_chain(ll, mt)
                  for ll, mt in zip(link_list, move_target)]
        link_list = [chain for chain, _ in chains]
        if _base_state is None and _split_state is None:
            cache_key = (
                tuple(tuple(id(link) for link in ll) for ll in link_list),
                tuple(id(mt) for mt in move_target),
                backend,
            )
            if not hasattr(self, '_batch_ik_multi_ee_solver_cache'):
                self._batch_ik_multi_ee_solver_cache = {}
            held_state = np.concatenate(
                [self._batch_ik_held_angles(held) for _, held in chains]
                + [np.zeros(0) if chain[0].parent is None
                   else chain[0].parent.worldcoords().T().ravel()
                   for chain, _ in chains])
            cached = self._batch_ik_multi_ee_solver_cache.get(cache_key)
            if cached is None or not np.array_equal(cached[1], held_state):
                cached = (create_batch_ik_solver(
                    self, link_list, move_target, backend_name=backend),
                    held_state)
                self._batch_ik_multi_ee_solver_cache[cache_key] = cached
            solver = cached[0]
        else:
            solver = create_batch_ik_solver(
                self, link_list, move_target, backend_name=backend)

        union_refs = solver.union_info['union_joint_refs']
        union_n_opt = solver.union_n_opt

        # Initial angles (in union opt space, not full robot angle vector).
        use_current_angles = True
        if initial_angles is None or (
                isinstance(initial_angles, str) and initial_angles == "random"):
            initial_angles_for_solver = None
            use_current_angles = False
        elif isinstance(initial_angles, str) and initial_angles == "current":
            current = np.array(
                [j.joint_angle() for j in union_refs], dtype=np.float64)
            initial_angles_for_solver = np.tile(current, (n_poses, 1))
        elif isinstance(initial_angles, np.ndarray):
            if initial_angles.shape == (n_poses, union_n_opt):
                initial_angles_for_solver = initial_angles.copy()
            else:
                raise ValueError(
                    "initial_angles for multi-EE must have shape ({}, {}), "
                    "got {}".format(n_poses, union_n_opt, initial_angles.shape))
        else:
            raise ValueError(
                "initial_angles must be None, 'random', 'current', or "
                "np.ndarray, got {}".format(type(initial_angles)))

        if translation_tolerance is not None or rotation_tolerance is not None:
            raise ValueError(
                "translation_tolerance and rotation_tolerance are not "
                "supported by multi-end-effector batch IK; pass a single "
                "move_target, or widen thre/rthre instead")

        solver_kwargs = dict(
            initial_angles=initial_angles_for_solver,
            max_iterations=stop,
            damping=0.01,
            pos_threshold=thre,
            rot_threshold=rthre,
            position_masks=position_mask,
            rotation_masks=rotation_mask,
            rotation_mirrors=rotation_mirror,
            task_weights=task_weights,
            attempts_per_pose=attempts_per_pose,
            random_initial_range=random_initial_range,
            retry_seed=retry_seed,
            use_current_angles=use_current_angles,
            select_closest_to_initial=(select_closest_to_initial
                                       and use_current_angles),
            joint_limit_avoidance=joint_limit_avoidance,
        )

        # Per-union-variable weights. The virtual chain joints always
        # end up at the leading union indices (first task to register them
        # owns 0..n_dof-1 and later tasks map to the same slots), so
        # base_weight overrides anything asked for there.
        union_n_opt = solver.union_n_opt
        weight_vec = _resolve_joint_weights(
            joint_weights, [getattr(ref, 'name', None) for ref in union_refs],
            union_n_opt)
        if _base_state is not None and _base_weight is not None:
            n_dof = _base_state['n_dof']
            base_weight_vec = np.broadcast_to(
                np.asarray(_base_weight, dtype=np.float64),
                (n_dof,)).copy()
            if np.any(base_weight_vec <= 0):
                raise ValueError("base_weight must be strictly positive")
            if weight_vec is None:
                weight_vec = np.ones(union_n_opt, dtype=np.float64)
            # Locate each virtual-chain joint in union_refs (they should
            # be at the beginning, but look them up explicitly rather
            # than assuming the position).
            chain_joints = _base_state['chain_joints']
            located = []
            for vj in chain_joints:
                for uidx, ref in enumerate(union_refs):
                    if ref is vj:
                        located.append(uidx)
                        break
            if len(located) != n_dof:
                raise RuntimeError(
                    "could not locate all virtual-chain joints in union "
                    "for base_weight wiring ({} of {})".format(
                        len(located), n_dof))
            weight_vec[np.asarray(located, dtype=np.int64)] = (
                base_weight_vec)
        if weight_vec is not None:
            solver_kwargs['joint_weights'] = weight_vec

        solver_kwargs['return_all_attempts'] = True
        solutions_array, success_array, errors_array, attempts_result = solver(
            target_positions_list, target_rotations_list, **solver_kwargs)
        solutions_np = np.asarray(solutions_array)
        success_np = np.asarray(success_array)

        # Map union opt solutions to robot's full angle vector. An id-keyed
        # dict turns the O(n_union * n_robot_joints) membership test into
        # O(n_union), and the double loop over poses and joints collapses
        # into a single fancy-indexed assignment.
        robot_joint_to_idx = self._batch_ik_av_index(_split_state)
        union_idx_list = []
        robot_idx_list = []
        for uidx, joint in enumerate(union_refs):
            ridx = robot_joint_to_idx.get(id(joint))
            if ridx is not None:
                union_idx_list.append(uidx)
                robot_idx_list.append(ridx)
        union_idx_arr = np.asarray(union_idx_list, dtype=np.int64)
        robot_idx_arr = np.asarray(robot_idx_list, dtype=np.int64)

        full_av_org = self.angle_vector()
        full_solutions_arr = np.tile(full_av_org, (n_poses, 1))
        if len(union_idx_arr) > 0:
            full_solutions_arr[:, robot_idx_arr] = \
                solutions_np[:, union_idx_arr]
        full_solutions = list(full_solutions_arr)

        success_flags = [bool(s) for s in success_np]
        attempt_counts = [attempts_per_pose] * n_poses

        base_poses = None
        virtual_idx_arr = None
        use_base = None
        if _base_state is not None:
            # Extract virtual-chain joint angles from the union solution by
            # looking up each virtual joint in union_refs.
            n_dof = _base_state['n_dof']
            chain_joints = _base_state['chain_joints']
            virtual_union_indices = []
            for vj in chain_joints:
                for uidx, ref in enumerate(union_refs):
                    if ref is vj:
                        virtual_union_indices.append(uidx)
                        break
            if len(virtual_union_indices) != n_dof:
                raise RuntimeError(
                    "Failed to locate all virtual-chain joints in union "
                    "(found {} of {}).".format(
                        len(virtual_union_indices), n_dof))
            virtual_idx_arr = np.asarray(virtual_union_indices,
                                         dtype=np.int64)
            use_base = _base_state['use_base']
            virtual_angles = solutions_np[:, virtual_idx_arr]
            base_poses = [
                self._virtual_chain_angles_to_base_pose(
                    virtual_angles[i], use_base, _base_state['base_frame'])
                for i in range(n_poses)
            ]

        attempts = BatchIKAttempts(
            attempts_result['solutions'],
            attempts_result['success'],
            attempts_result['errors'],
            full_av_org,
            robot_idx_arr.tolist(),
            union_idx_arr.tolist(),
            use_base=use_base,
            base_solution_indices=virtual_idx_arr,
            base_frame=(None if _base_state is None
                        else _base_state['base_frame']))

        return BatchIKResult(full_solutions, success_flags, attempt_counts,
                             base_poses=base_poses, attempts=attempts)

    def inverse_kinematics_loop(self,
                                dif_pos,
                                dif_rot,
                                move_target,
                                link_list=None,
                                target_coords=None,
                                **kwargs):
        """move move_target using dif_pos and dif_rot.

        Parameters
        ----------
        TODO

        Returns
        -------
        TODO
        """
        target_coords = listify(target_coords)
        if link_list is None:
            if not isinstance(move_target, list):
                link_list = self.link_lists(move_target.parent)
            else:
                link_list = list(
                    map(lambda mt: self.link_lists(mt.parent),
                        move_target))

        # Suppress internal deprecation warning
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            return super(RobotModel, self).inverse_kinematics_loop(
                dif_pos, dif_rot,
                link_list=link_list, move_target=move_target,
                target_coords=target_coords, **kwargs)

    def inverse_kinematics_loop_for_look_at(
            self, move_target, look_at,
            link_list,
            rotation_mask='xy',
            position_mask=False,
            rthre=0.001,
            **kwargs):
        """Solve look at inverse kinematics

        Parameters
        ----------
        look_at : list or np.ndarray or Coordinates

        Returns
        -------

        """
        if isinstance(look_at, Coordinates):
            look_at_pos = look_at.worldpos()
        else:
            look_at_pos = look_at

        kwargs.pop('stop', 100)
        self.calc_target_joint_dimension(link_list)
        target_coords = orient_coords_to_axis(
            make_coords(pos=look_at_pos),
            look_at_pos - move_target.worldpos())

        return self.inverse_kinematics(target_coords,
                                       move_target=move_target,
                                       link_list=link_list,
                                       position_mask=position_mask,
                                       rotation_mask=rotation_mask,
                                       **kwargs)

    def look_at_hand(self, coords):
        if coords == 'rarm':
            coords = self.rarm.end_coords
        elif coords == 'larm':
            coords = self.larm.end_coords
        self.inverse_kinematics_loop_for_look_at(
            self.head_end_coords,
            coords.worldpos(),
            self.head.link_list)

    def look_at(self, coords, target=None, link_list=None):
        if target is None:
            target = self.head_end_coords
        if link_list is None:
            link_list = self.head.link_list
        return self.inverse_kinematics_loop_for_look_at(
            target, coords.worldpos(), link_list)

    @staticmethod
    def sanitize_joint_limits(min_angles, max_angles, joint_limit_eps=0.001):
        """Sanitize joint limits.

        Sanitize joint limits, replacing infinities and ensuring the range
        is non-zero.

        """
        min_angles = np.array(min_angles)
        max_angles = np.array(max_angles)
        min_angles = np.where(min_angles == -np.inf, -np.pi, min_angles)
        max_angles = np.where(max_angles == np.inf, np.pi, max_angles)
        if np.any((max_angles - min_angles) < joint_limit_eps):
            raise ValueError(
                'Joint limits are too narrow, '
                'leading to zero standard deviation in samples.')
        return min_angles, max_angles

    @staticmethod
    def joint_list_from_link_list(link_list, ignore_fixed_joint=True):
        """Generate a list of joints from a list of links.

        Generate a list of joints from a list of links, optionally ignoring
        fixed joints.

        """
        if ignore_fixed_joint:
            return [l.joint for l in link_list if hasattr(l, 'joint')
                    and l.joint.__class__.__name__ != 'FixedJoint']
        else:
            return [l.joint for l in link_list if hasattr(l, 'joint')]

    @staticmethod
    def filter_movable_links(link_list):
        """Filter link list to include only links with movable joints.

        Parameters
        ----------
        link_list : list of Link
            List of links to filter.

        Returns
        -------
        list of Link
            Links that have movable (non-fixed) joints.

        Examples
        --------
        >>> from skrobot.models import PR2
        >>> robot = PR2()
        >>> all_links = robot.link_lists(robot.r_gripper_tool_frame, robot.root_link)
        >>> movable = RobotModel.filter_movable_links(all_links)
        """
        return [l for l in link_list if hasattr(l, 'joint')
                and l.joint is not None
                and l.joint.__class__.__name__ != 'FixedJoint']

    @staticmethod
    def joint_limits_from_joint_list(joint_list):
        """Compute joint limits from a list of joints.

        """
        return RobotModel.sanitize_joint_limits(
            [j.min_angle for j in joint_list],
            [j.max_angle for j in joint_list],
            joint_limit_eps=0.001)

    def update_mass_properties(self):
        """Update robot mass properties by summing over all links.

        Returns
        -------
        dict
            Dictionary containing total mass, center of mass, and inertia tensor.
        """
        total_mass = 0.0
        total_moment = np.zeros(3)

        for link in self.link_list:
            if hasattr(link, 'mass') and link.mass > 0:
                total_mass += link.mass
                if link.centroid is not None:
                    com_world = link.worldpos() + link.worldrot().dot(link.centroid)
                else:
                    com_world = link.worldpos()
                total_moment += link.mass * com_world

        if total_mass > 0:
            total_centroid = total_moment / total_mass
        else:
            warnings.warn(
                'None of the links has mass, so the centroid is undefined and '
                'set to the origin. Does the URDF have <inertial> elements?',
                RuntimeWarning, stacklevel=2)
            total_centroid = np.zeros(3)

        # Calculate inertia tensor about total centroid
        total_inertia = np.zeros((3, 3))
        for link in self.link_list:
            if hasattr(link, 'mass') and link.mass > 0:
                if link.centroid is not None:
                    com_world = link.worldpos() + link.worldrot().dot(link.centroid)
                else:
                    com_world = link.worldpos()

                # Transform link inertia to world frame
                R = link.worldrot()
                link_inertia_world = R.dot(link.inertia_tensor).dot(R.T)

                # Parallel axis theorem
                r = com_world - total_centroid
                r_cross = skew_symmetric_matrix(r)
                total_inertia += link_inertia_world - link.mass * r_cross.dot(r_cross)

        return {
            'total_mass': total_mass,
            'total_centroid': total_centroid,
            'total_inertia': total_inertia
        }

    def centroid(self, update_mass_properties=True):
        """Calculate total robot centroid (Center Of Gravity, COG) in world coordinates.

        Parameters
        ----------
        update_mass_properties : bool, optional
            If True, recalculate total mass properties for all links and return
            the total robot centroid. If False, return pre-computed centroid
            without recalculation. Default is True.

        Returns
        -------
        numpy.ndarray
            3D vector of robot centroid position [m] in world coordinates.

        Notes
        -----
        This method calculates the center of gravity (centroid) of the entire robot
        by considering the mass and centroid of each link. The calculation is based
        on the weighted average of all link centroids in world coordinates.

        The centroid is calculated as:
        centroid = sum(mass_i * position_i) / sum(mass_i)

        where mass_i and position_i are the mass and world position of link i.

        Examples
        --------
        >>> robot = RobotModel()
        >>> cog = robot.centroid()  # Calculate and return centroid
        >>> cog_cached = robot.centroid(update_mass_properties=False)  # Use cached values
        """
        if update_mass_properties:
            mass_props = self.update_mass_properties()
            # Update the cache with the latest mass properties
            self._cached_mass_props = mass_props
            return mass_props['total_centroid']
        else:
            # Return cached centroid if available
            if hasattr(self, '_cached_mass_props'):
                return self._cached_mass_props['total_centroid']
            else:
                # If no cached values, calculate once
                mass_props = self.update_mass_properties()
                self._cached_mass_props = mass_props
                return mass_props['total_centroid']

    def calc_cog_jacobian_from_link_list(
            self,
            link_list=None,
            translation_axis=True,
            update_mass_properties=True,
            col_offset=0,
            n_joint_dimension=None,
            jacobian=None):
        """Compute the Jacobian of the centre of gravity (CoG).

        The CoG Jacobian relates joint velocities to the world-frame
        velocity of the robot's centre of gravity:

        .. math::

           \\mathbf{J}_c
           = \\frac{1}{M} \\sum_i m_i \\mathbf{J}_{c_i}

        where :math:`\\mathbf{J}_{c_i}` is the linear-velocity Jacobian
        of link *i*'s CoM, :math:`m_i` is its mass, and :math:`M` is the
        total robot mass. For a rotational joint *j* with world axis
        :math:`\\hat{a}_j` and origin :math:`\\mathbf{p}_j`,
        :math:`\\mathbf{J}_{c_i,j} = \\hat{a}_j \\times
        (\\mathbf{c}_i^{\\text{world}} - \\mathbf{p}_j)` if joint *j* is
        an ancestor of link *i*, and zero otherwise. For a linear
        (prismatic) joint, the column is :math:`\\hat{a}_j` for every
        affected link. The :class:`PlanarJoint` and
        :class:`FloatingJoint` virtual base joints used by
        ``use_base='planar'`` / ``'6dof'`` are handled by composing
        these primitives along the multi-DoF chain.

        Parameters
        ----------
        link_list : list, optional
            Joint chain(s) over which the Jacobian columns are filled.
            Either a flat list of links or a list of lists (multi-EE
            convention). If None, uses ``self.link_list``.
        translation_axis : str, bool, list, or numpy.ndarray
            Selects which CoG axes are constrained.  ``True`` keeps all
            three (xyz); ``'xy'`` returns a 2-row Jacobian for the
            horizontal projection of the CoM (the standard ZMP
            formulation); ``'z'`` returns a 1-row Jacobian for the
            vertical CoM. Lists/arrays are passed to
            :func:`normalize_mask`.
        update_mass_properties : bool
            If True (default), recompute link world poses + total mass
            via :meth:`update_mass_properties` before assembling the
            Jacobian. Pass False if the IK loop has already updated
            mass properties this iteration to avoid redundant work.
        col_offset : int
            Column offset into the destination Jacobian. Used by
            ``inverse_kinematics_loop`` when stacking the CoG row(s)
            into the augmented system.
        n_joint_dimension : int, optional
            Total joint DoF used by the IK problem. If None, derived
            from the union link list.
        jacobian : numpy.ndarray, optional
            Pre-allocated output array of shape ``(n_axes, dim)`` where
            ``n_axes = sum(translation_axis_mask)``. If None, a new
            array is allocated.

        Returns
        -------
        numpy.ndarray
            CoG Jacobian of shape ``(n_axes, n_joint_dimension)``.
        """
        if update_mass_properties:
            self.update_mass_properties()

        # Resolve translation axis mask.
        axis_mask = normalize_mask(translation_axis)
        selected_axes = np.where(np.asarray(axis_mask) == 1)[0]
        n_axes = int(selected_axes.size)
        if n_axes == 0:
            raise ValueError(
                'translation_axis must select at least one CoG axis, '
                'got {!r}'.format(translation_axis))

        # Total mass.
        total_mass = 0.0
        massive_links = []
        for link in self.link_list:
            m = getattr(link, 'mass', 0.0) or 0.0
            if m > 0:
                total_mass += float(m)
                massive_links.append(link)
        if total_mass <= 0:
            raise ValueError(
                'Total robot mass is zero -- did the URDF inertial '
                'block load correctly?')

        # Pre-compute each link's world CoM to amortise across joints.
        link_world_com = []
        for link in massive_links:
            if link.centroid is not None:
                com_i = link.worldpos() + link.worldrot().dot(link.centroid)
            else:
                com_i = link.worldpos()
            link_world_com.append(com_i)

        # Resolve link_list and the joint chain we iterate over.
        if link_list is None:
            link_list = self.link_list
        if (isinstance(link_list, list) and len(link_list) > 0
                and isinstance(link_list[0], list)):
            sub_link_lists = link_list
        else:
            sub_link_lists = [list(link_list)]
        union_link_list = self.calc_union_link_list(sub_link_lists)
        if n_joint_dimension is None:
            n_joint_dimension = self.calc_target_joint_dimension(
                union_link_list)
        if jacobian is None:
            jacobian = np.zeros(
                (n_axes, n_joint_dimension), dtype=np.float64)

        # For each joint column, sum mass-weighted contributions from
        # every massive link the joint is an ancestor of.
        col = col_offset
        col_end = col_offset + self.calc_target_joint_dimension(
            union_link_list)
        for ul in union_link_list:
            if col >= col_end:
                break
            joint = ul.joint
            if joint is None:
                continue
            jdof = joint.joint_dof
            self._fill_cog_jacobian_columns(
                jacobian, col, joint, massive_links, link_world_com,
                total_mass, selected_axes,
            )
            col += jdof
        return jacobian

    def _fill_cog_jacobian_columns(self, jacobian, col, joint, massive_links,
                                    link_world_com, total_mass, selected_axes):
        """Write the CoG Jacobian column(s) for a single joint.

        Handles RotationalJoint, LinearJoint, FixedJoint and every
        :class:`~skrobot.model.joint.MultiDoFJoint` (planar, floating,
        omni-wheel), whose columns come from its ``motion_axes()``.
        """
        if isinstance(joint, FixedJoint):
            return

        # Determine which massive links this joint affects.
        affected_idx = [
            i for i, lk in enumerate(massive_links)
            if self._is_relevant(joint, lk)
        ]
        if not affected_idx:
            return

        # Mass-weighted sum over affected links of (link.mass * com_i_world).
        m_aff = 0.0
        m_com_sum = np.zeros(3, dtype=np.float64)
        for i in affected_idx:
            m_i = float(massive_links[i].mass)
            m_aff += m_i
            m_com_sum += m_i * link_world_com[i]

        parent_link = joint.parent_link
        default_coords = joint.default_coords
        parent_rot = parent_link.worldcoords()._rotation
        joint_origin = joint.child_link.worldpos()
        joint_world_rot = parent_rot.dot(default_coords._rotation)

        if isinstance(joint, RotationalJoint):
            paxis = joint.axis
            if not isinstance(paxis, np.ndarray):
                paxis = convert_to_axis_vector(paxis)
            z_world = joint_world_rot.dot(paxis)
            # Mass-weighted CoM position relative to joint origin.
            r = m_com_sum - m_aff * joint_origin
            col_data = np.cross(z_world, r) / total_mass
            jacobian[:, col] = col_data[selected_axes]
            return

        if isinstance(joint, LinearJoint):
            paxis = joint.axis
            if not isinstance(paxis, np.ndarray):
                paxis = convert_to_axis_vector(paxis)
            z_world = joint_world_rot.dot(paxis)
            col_data = (m_aff / total_mass) * z_world
            jacobian[:, col] = col_data[selected_axes]
            return

        if isinstance(joint, MultiDoFJoint):
            # Planar, floating, omni-wheel: each entry translates along
            # or turns about an axis in the joint frame, the same axes
            # the joint's own end-effector Jacobian uses.
            r_total = m_com_sum - m_aff * joint_origin
            for k, (kind, axis) in enumerate(joint.motion_axes()):
                axis_w = joint_world_rot.dot(axis)
                if kind == 'linear':
                    col_data = (m_aff / total_mass) * axis_w
                else:
                    col_data = np.cross(axis_w, r_total) / total_mass
                jacobian[:, col + k] = col_data[selected_axes]
            return

        # Unknown joint type: leave columns at zero.

    def calc_vel_for_cog(
            self,
            target_centroid_pos,
            translation_axis=True,
            cog_gain=1.0,
            update_mass_properties=True,
            centroid_offset_func=None):
        """Compute the desired CoG velocity (delta) toward a world target.

        Used by ``inverse_kinematics_loop`` together with
        :meth:`calc_cog_jacobian_from_link_list` to drive the centre of
        gravity to a specified world-frame position.

        Parameters
        ----------
        target_centroid_pos : array-like
            Desired CoG position in world coordinates.
        translation_axis : str, bool, list, or numpy.ndarray
            Selects which CoG axes participate in the error.
        cog_gain : float
            Gain on the CoG error vector. ``1.0`` aims to close the
            error in one IK iteration; smaller values are more
            conservative.
        update_mass_properties : bool
            If True, refresh ``self.update_mass_properties()`` before
            reading the current CoG. Pass False from inside the IK loop
            after a recent update to amortise cost.
        centroid_offset_func : callable or None
            If provided, the result is shifted by
            ``centroid_offset_func()`` before computing the error. Used
            when a non-link-attached object (e.g. carried payload)
            should be considered part of the CoG.

        Returns
        -------
        numpy.ndarray
            Desired velocity vector of length ``sum(axis_mask)``.
        """
        if update_mass_properties:
            mp = self.update_mass_properties()
            cur_cog = mp['total_centroid']
        else:
            cur_cog = self.centroid(update_mass_properties=False)
        if centroid_offset_func is not None:
            cur_cog = cur_cog + np.asarray(
                centroid_offset_func(), dtype=np.float64)
        target = np.asarray(target_centroid_pos, dtype=np.float64)
        axis_mask = normalize_mask(translation_axis)
        selected_axes = np.where(np.asarray(axis_mask) == 1)[0]
        diff = target[selected_axes] - cur_cog[selected_axes]
        return float(cog_gain) * diff

    @staticmethod
    def _inverse_dynamics_base(link_list):
        """Return the coordinates that carry the topmost link of link_list.

        Parameters
        ----------
        link_list : list of Link
            Links that carry a joint.

        Returns
        -------
        base : Coordinates or None
            None when the topmost link has no parent.
        """
        link_ids = set(id(link) for link in link_list)
        base = None
        current = link_list[0]
        while current is not None:
            if id(current) in link_ids:
                base = current.parent
            current = current.parent
        return base

    def _get_cached_inverse_dynamics_fn(self, link_list=None, backend='numpy'):
        """Get or create cached differentiable inverse dynamics function.

        Parameters
        ----------
        link_list : list, optional
            List of links. If None, uses all joints.
        backend : str or Backend, optional
            Backend to use ('numpy' or 'jax'). Defaults to 'numpy'.
            JAX backend provides ~300x speedup but requires JAX installation.

        Returns
        -------
        id_fn : callable
            Function that takes (q, gravity) and returns joint torques.
            Gravity and external loads are in the world frame, for the
            pose the robot has when it is called.
        """
        from skrobot.backend import get_backend
        from skrobot.dynamics import build_inverse_dynamics_fn

        # Determine link list
        if link_list is None:
            link_list = [j.child_link for j in self.joint_list if j is not None]

        # Check if we need to rebuild the cached function
        link_names = tuple(l.name for l in link_list)

        # Compute a hash of mass properties to detect changes
        mass_list = []
        for link in self.link_list:
            mass = getattr(link, 'mass', None)
            if mass is not None:
                mass_list.append((link.name, mass) + tuple(
                    None if value is None
                    else np.asarray(value, dtype=np.float64).tobytes()
                    for value in (link.centroid, link.inertia_tensor)))
        # Links outside link_list are fixed, in the pose they have now, to the
        # link that carries them, so their joints must not have moved since.
        link_ids = set(id(link) for link in link_list)
        for link in self.link_list:
            if (id(link) not in link_ids and link.joint is not None
                    and link.joint.is_movable):
                mass_list.append((link.name, np.asarray(
                    link.joint.joint_angle(), dtype=np.float64).tobytes()))
        mass_hash = hash(tuple(mass_list))

        # Get backend name for caching
        if isinstance(backend, str):
            backend_name = backend
        else:
            backend_name = getattr(backend, 'name', 'numpy')

        # Check if cache is still valid
        cache_valid = (
            self._cached_inverse_dynamics_link_list == link_names and
            self._cached_inverse_dynamics_mass_hash == mass_hash
        )

        if not cache_valid:
            # Invalidate all cached functions
            self._cached_inverse_dynamics_fns = {}
            self._cached_inverse_dynamics_link_list = link_names
            self._cached_inverse_dynamics_mass_hash = mass_hash

        # Check if we have cached function for this backend
        if backend_name in self._cached_inverse_dynamics_fns:
            return self._cached_inverse_dynamics_fns[backend_name]

        # Build new function
        if isinstance(backend, str):
            backend = get_backend(backend)

        built_fn = build_inverse_dynamics_fn(
            self, link_list=link_list, backend=backend,
            include_all_mass_links=True
        )

        # The built function has the pose of the base baked in. Turning the
        # base is the same as turning everything given in the world frame the
        # other way, which spares building (and compiling) it again.
        base = self._inverse_dynamics_base(link_list)
        built_rot = None if base is None else base.worldrot().copy()

        def id_fn(q, gravity, external_forces=None, external_moments=None,
                  point_forces=None, base_rot=None, base_motion=None,
                  **kwargs):
            if base is not None:
                if base_rot is None:
                    base_rot = base.worldrot()
                to_built = base_rot @ built_rot.T
                gravity = np.asarray(gravity) @ to_built
                if external_forces is not None:
                    external_forces = external_forces @ to_built
                if external_moments is not None:
                    external_moments = external_moments @ to_built
                if point_forces is not None:
                    point_forces = point_forces @ to_built
                if base_motion is not None:
                    base_motion = base_motion @ to_built
            return built_fn(q, gravity=gravity,
                            external_forces=external_forces,
                            external_moments=external_moments,
                            point_forces=point_forces,
                            base_motion=base_motion, **kwargs)

        # Cache it
        self._cached_inverse_dynamics_fns[backend_name] = id_fn

        return id_fn

    def inverse_dynamics(self, external_forces=None, external_moments=None,
                         external_coords=None, gravity=None, backend='numpy'):
        """Compute joint torques using inverse dynamics (Newton-Euler algorithm).

        Parameters
        ----------
        external_forces : list of np.ndarray, optional
            External forces [N] applied at external_coords, in the world
            frame.
        external_moments : list of np.ndarray, optional
            External moments [Nm] applied at external_coords, in the world
            frame.
        external_coords : list of coordinates, optional
            Coordinate frames where external forces/moments are applied.
        gravity : np.ndarray, optional
            Gravity vector [m/s^2]. Defaults to [0, 0, -9.80665].
        backend : str, optional
            Backend to use ('numpy' or 'jax'). Defaults to 'numpy'.
            JAX backend provides ~300x speedup but requires JAX installation.

        Returns
        -------
        joint_torques : np.ndarray
            Joint torques [Nm] or forces [N] for linear joints.
        """
        if gravity is None:
            gravity = np.array([0, 0, -9.80665])

        # Use differentiable inverse dynamics function
        id_fn = self._get_cached_inverse_dynamics_fn(backend=backend)

        # Use helper to preprocess external forces and moments
        from skrobot.dynamics import preprocess_external_forces

        (ext_forces_arr, ext_moments_arr,
         point_forces, point_force_link_indices,
         point_force_local_positions) = preprocess_external_forces(
            self, external_forces, external_moments, external_coords)

        # Get current joint angles
        q = self.angle_vector()

        return id_fn(q, qd=None, qdd=None, gravity=gravity,
                     external_forces=ext_forces_arr,
                     external_moments=ext_moments_arr,
                     point_forces=point_forces,
                     point_force_link_indices=point_force_link_indices,
                     point_force_local_positions=point_force_local_positions)

    def _base_motion(self, root_coords_prev, root_coords, root_coords_next,
                     dt):
        """Compute how the base of the inverse dynamics moves.

        Parameters
        ----------
        root_coords_prev, root_coords, root_coords_next : coordinates or None
            Root link coordinates, dt apart. None for root_coords means the
            current ones.
        dt : float
            Time step [s].

        Returns
        -------
        base_rot : np.ndarray, shape (3, 3)
            Orientation of the base.
        base_motion : np.ndarray, shape (4, 3)
            Linear velocity, angular velocity, linear acceleration and
            angular acceleration of the base in the world frame.
        """
        root = self._find_fullbody_root_link()
        base = self._inverse_dynamics_base(
            [j.child_link for j in self.joint_list if j is not None])
        if base is None:
            raise ValueError(
                'root_coords needs a root link that carries the joints.')
        # The base is fixed to the root link.
        local_pos = root.worldrot().T @ (base.worldpos() - root.worldpos())
        local_rot = root.worldrot().T @ base.worldrot()

        def base_pose(coords):
            if coords is None:
                return None
            return (coords.worldpos() + coords.worldrot() @ local_pos,
                    coords.worldrot() @ local_rot)

        def displacement(start, end):
            """Translation and rotation vector from start to end."""
            return np.array([
                end[0] - start[0],
                rotation_matrix_to_axis_angle_vector(end[1] @ start[1].T)])

        current = base_pose(root if root_coords is None else root_coords)
        steps = []
        if root_coords_prev is not None:
            steps.append(displacement(base_pose(root_coords_prev), current))
        if root_coords_next is not None:
            steps.append(displacement(current, base_pose(root_coords_next)))
        velocity = np.zeros((2, 3))
        acceleration = np.zeros((2, 3))
        if steps:
            velocity = sum(steps) / (len(steps) * dt)
        if len(steps) == 2:
            acceleration = (steps[1] - steps[0]) / dt ** 2
        return current[1], np.concatenate([velocity, acceleration])

    def torque_vector(self, force_list=None, moment_list=None, target_coords=None,
                      calc_statics_p=True, dt=0.005, av=None, av_prev=None, av_next=None,
                      root_coords=None, root_coords_prev=None, root_coords_next=None,
                      gravity=None, backend='numpy'):
        """Calculate joint torques using inverse dynamics.

        This method computes the joint torques required to achieve
        specified motions while balancing external forces using inverse dynamics.

        Parameters
        ----------
        force_list : list of np.ndarray, optional
            External forces [N] applied at target_coords, in the world
            frame.
        moment_list : list of np.ndarray, optional
            External moments [Nm] applied at target_coords, in the world
            frame.
        target_coords : list of coordinates, optional
            Coordinate frames where forces/moments are applied.
        calc_statics_p : bool, optional
            If True, compute statics only. If False, compute full dynamics.
            Defaults to True.
        dt : float, optional
            Time step for finite difference computation [s]. Defaults to 0.005.
        av : np.ndarray, optional
            Current joint angle vector [rad]. If None, uses current angles.
        av_prev : np.ndarray, optional
            Previous joint angle vector [rad]. For dynamics computation.
        av_next : np.ndarray, optional
            Next joint angle vector [rad]. For dynamics computation.
        root_coords : coordinates, optional
            Current root link coordinates. If None, uses current coordinates.
        root_coords_prev : coordinates, optional
            Previous root link coordinates. For dynamics computation.
        root_coords_next : coordinates, optional
            Next root link coordinates. For dynamics computation. As for
            the joints, the acceleration needs both the previous and the
            next ones.
        gravity : np.ndarray, optional
            Gravity vector [m/s^2]. Defaults to [0, 0, -9.81].
        backend : str, optional
            Backend to use ('numpy' or 'jax'). Defaults to 'numpy'.
            JAX backend provides ~300x speedup but requires JAX installation.

        Returns
        -------
        joint_torques : np.ndarray
            Joint torques [Nm] or forces [N] for linear joints required to
            achieve the specified motion and balance external forces.

        Examples
        --------
        >>> # Compute static torques to balance gravity
        >>> torques = robot.torque_vector()
        >>>
        >>> # Compute torques with external force on end effector
        >>> force = np.array([10, 0, 0])  # 10N in x direction
        >>> torques = robot.torque_vector(
        ...     force_list=[force],
        ...     target_coords=[robot.rarm.end_coords]
        ... )
        >>>
        >>> # Compute dynamic torques for motion
        >>> torques = robot.torque_vector(
        ...     calc_statics_p=False,
        ...     av_prev=prev_angles,
        ...     av=curr_angles,
        ...     av_next=next_angles,
        ...     dt=0.01
        ... )
        >>>
        >>> # Use JAX backend for ~300x speedup
        >>> torques = robot.torque_vector(backend='jax')
        """
        if av is None:
            av = self.angle_vector()

        # Handle gravity settings
        if gravity is None:
            gravity = np.array([0, 0, -9.80665])

        # Update robot configuration
        self.angle_vector(av)

        # Use cached differentiable function
        id_fn = self._get_cached_inverse_dynamics_fn(backend=backend)

        # Use helper to preprocess external forces and moments
        from skrobot.dynamics import preprocess_external_forces
        from skrobot.dynamics import preprocess_velocities

        (external_forces, external_moments,
         point_forces, point_force_link_indices,
         point_force_local_positions) = preprocess_external_forces(
            self, force_list, moment_list, target_coords)

        # Handle dynamic case: compute velocities and accelerations
        qd = None
        qdd = None

        if not calc_statics_p:
            if av_prev is not None or av_next is not None:
                qd, qdd = preprocess_velocities(av_prev, av, av_next, dt)

        base_rot, base_motion = None, None
        moving_base = not calc_statics_p and (
            root_coords_prev is not None or root_coords_next is not None)
        if root_coords is not None or moving_base:
            base_rot, base_motion = self._base_motion(
                root_coords_prev, root_coords, root_coords_next, dt)
        if not moving_base:
            base_motion = None
        elif qd is None:
            qd, qdd = np.zeros(len(av)), np.zeros(len(av))

        return id_fn(av, qd=qd, qdd=qdd, gravity=gravity,
                     base_rot=base_rot, base_motion=base_motion,
                     external_forces=external_forces,
                     external_moments=external_moments,
                     point_forces=point_forces,
                     point_force_link_indices=point_force_link_indices,
                     point_force_local_positions=point_force_local_positions)

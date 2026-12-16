"""Backend-agnostic differentiable kinematics.

This module provides forward kinematics and Jacobian computation that works
with any differentiable backend (NumPy, JAX, PyTorch).
"""

import numpy as np

from skrobot.backend import rodrigues_rotation as _rodrigues_rotation
from skrobot.coordinates.math import normalize_axis_mask
from skrobot.coordinates.math import skew_symmetric_matrix


# =============================================================================
# Lie Group Utilities for Rotation Error
# =============================================================================

def rotation_error_so3_log(actual_rot, target_rot):
    """Compute rotation error using SO(3) logarithmic map.

    Uses jaxlie's SO3 logarithmic map to compute the rotation error
    as an axis-angle vector. This provides better numerical properties
    than the anti-symmetric extraction method, especially for large rotations.

    The error is computed as: log(actual_rot^T @ target_rot)
    which gives the rotation needed to go from actual to target in the
    local (body) frame.

    Parameters
    ----------
    actual_rot : jax.Array
        Actual rotation matrix (3, 3).
    target_rot : jax.Array
        Target rotation matrix (3, 3).

    Returns
    -------
    jax.Array
        Rotation error vector (3,) in axis-angle representation.
        The magnitude is the rotation angle in radians.

    Notes
    -----
    This function requires jaxlie to be installed. It is designed
    for use with JAX-based solvers.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> actual = jnp.eye(3)
    >>> target = jnp.eye(3)
    >>> err = rotation_error_so3_log(actual, target)
    >>> jnp.allclose(err, jnp.zeros(3))
    True
    """
    import jaxlie

    actual_so3 = jaxlie.SO3.from_matrix(actual_rot)
    target_so3 = jaxlie.SO3.from_matrix(target_rot)
    # Compute error in local frame: (actual^{-1} @ target).log()
    # This gives the rotation from actual to target
    error_so3 = actual_so3.inverse() @ target_so3
    return error_so3.log()


def pose_error_se3_log(actual_pos, actual_rot, target_pos, target_rot):
    """Compute pose error using SE(3) logarithmic map.

    Uses jaxlie's SE3 logarithmic map to compute the full pose error
    as a 6D vector (3D translation + 3D rotation). This provides a
    unified error representation on the SE(3) manifold.

    Parameters
    ----------
    actual_pos : jax.Array
        Actual position (3,).
    actual_rot : jax.Array
        Actual rotation matrix (3, 3).
    target_pos : jax.Array
        Target position (3,).
    target_rot : jax.Array
        Target rotation matrix (3, 3).

    Returns
    -------
    jax.Array
        Pose error vector (6,) where:
        - [0:3] is the translation error
        - [3:6] is the rotation error (axis-angle)

    Notes
    -----
    This function requires jaxlie to be installed. The SE(3) logarithmic
    map provides a mathematically principled way to measure pose differences
    that respects the geometry of rigid body transformations.
    """
    import jaxlie

    actual_so3 = jaxlie.SO3.from_matrix(actual_rot)
    target_so3 = jaxlie.SO3.from_matrix(target_rot)
    actual_se3 = jaxlie.SE3.from_rotation_and_translation(actual_so3, actual_pos)
    target_se3 = jaxlie.SE3.from_rotation_and_translation(target_so3, target_pos)
    # Compute error: (actual^{-1} @ target).log()
    error_se3 = actual_se3.inverse() @ target_se3
    return error_se3.log()


def rotation_error_so3_log_batch(actual_rot_batch, target_rot_batch):
    """Compute batched rotation error using SO(3) logarithmic map.

    Vectorized version of rotation_error_so3_log for batch processing.

    Parameters
    ----------
    actual_rot_batch : jax.Array
        Actual rotation matrices (batch, 3, 3).
    target_rot_batch : jax.Array
        Target rotation matrices (batch, 3, 3).

    Returns
    -------
    jax.Array
        Rotation error vectors (batch, 3) in axis-angle representation.

    Notes
    -----
    This function requires jaxlie to be installed. Uses jax.vmap for
    efficient batch processing.
    """
    import jax
    import jaxlie

    def single_rot_error(actual_rot, target_rot):
        actual_so3 = jaxlie.SO3.from_matrix(actual_rot)
        target_so3 = jaxlie.SO3.from_matrix(target_rot)
        error_so3 = actual_so3.inverse() @ target_so3
        return error_so3.log()

    return jax.vmap(single_rot_error)(actual_rot_batch, target_rot_batch)


# =============================================================================
# Helper Functions for IK Solvers
# =============================================================================

def _create_mirror_rotation_matrix(axis, backend=None):
    """Create a 180-degree rotation matrix around the specified axis.

    Parameters
    ----------
    axis : str
        Axis to rotate around ('x', 'y', or 'z').
    backend : object, optional
        Backend to use. If None, returns numpy array.

    Returns
    -------
    array
        3x3 rotation matrix, or None if axis is None.
    """
    if axis is None:
        return None

    if axis == 'x':
        mat = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    elif axis == 'y':
        mat = np.array([[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]])
    elif axis == 'z':
        mat = np.array([[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])
    else:
        return None

    if backend is not None:
        return backend.array(mat)
    return mat


def _get_mimic_joint_info(fk_params):
    """Extract mimic joint information from FK parameters.

    Parameters
    ----------
    fk_params : dict
        FK parameters from extract_fk_parameters.

    Returns
    -------
    tuple
        (mimic_parent_indices, mimic_multipliers, mimic_offsets, non_mimic_indices, n_opt)
    """
    n_joints = fk_params['n_joints']
    mimic_parent_indices = fk_params.get(
        'mimic_parent_indices', np.array([-1] * n_joints, dtype=np.int32))
    mimic_multipliers = fk_params.get('mimic_multipliers', np.ones(n_joints))
    mimic_offsets = fk_params.get('mimic_offsets', np.zeros(n_joints))

    non_mimic_indices = np.array(
        [i for i in range(n_joints) if mimic_parent_indices[i] < 0],
        dtype=np.int32)
    n_opt = len(non_mimic_indices)

    return mimic_parent_indices, mimic_multipliers, mimic_offsets, non_mimic_indices, n_opt


def _group_attempts(solutions, success_flags, errors, n_targets,
                    attempts_per_pose):
    """Group a solver's flat per-attempt output by target.

    Solvers expand ``attempts_per_pose`` by repeating each target, so the
    flat arrays are laid out as ``target 0 attempt 0, target 0 attempt 1,
    ..., target 1 attempt 0, ...``. This restores the attempt axis so a
    caller can look at every attempt instead of only the selected one.

    Parameters
    ----------
    solutions : array-like
        Joint angles of every attempt, ``(n_targets * attempts, n_cols)``.
    success_flags : array-like
        Per-attempt success flags, ``(n_targets * attempts,)``.
    errors : array-like
        Per-attempt combined errors, ``(n_targets * attempts,)``.
    n_targets : int
        Number of target poses.
    attempts_per_pose : int
        Number of attempts per target.

    Returns
    -------
    dict
        ``{'solutions': (n_targets, attempts, n_cols) float array,
        'success': (n_targets, attempts) bool array,
        'errors': (n_targets, attempts) float array}``.
    """
    solutions = np.asarray(solutions)
    return {
        'solutions': solutions.reshape(
            n_targets, attempts_per_pose, solutions.shape[-1]),
        'success': np.asarray(success_flags).reshape(
            n_targets, attempts_per_pose).astype(bool),
        'errors': np.asarray(errors).reshape(
            n_targets, attempts_per_pose).astype(np.float64),
    }


def _select_best_attempts(solutions, success_flags, errors, n_targets, attempts_per_pose,
                          n_joints, select_closest_to_initial=False, initial_angles=None):
    """Select the best solution from multiple attempts per target.

    Parameters
    ----------
    solutions : np.ndarray
        All solutions (n_targets * attempts_per_pose, n_joints).
    success_flags : np.ndarray
        Success flags (n_targets * attempts_per_pose,).
    errors : np.ndarray
        Combined errors (n_targets * attempts_per_pose,).
    n_targets : int
        Number of target poses.
    attempts_per_pose : int
        Number of attempts per target.
    n_joints : int
        Number of joints.
    select_closest_to_initial : bool
        If True, prefer solutions closest to initial angles.
    initial_angles : np.ndarray, optional
        Initial angles for distance comparison.

    Returns
    -------
    tuple
        (best_solutions, best_success, best_errors)
    """
    solutions = solutions.reshape(n_targets, attempts_per_pose, n_joints)
    success_flags = success_flags.reshape(n_targets, attempts_per_pose)
    errors = errors.reshape(n_targets, attempts_per_pose)

    if select_closest_to_initial and initial_angles is not None:
        init_angles = np.asarray(initial_angles)
        if init_angles.ndim == 1:
            init_angles = np.tile(init_angles, (n_targets, 1))

        best_indices = []
        for i in range(n_targets):
            # What counts as solved is the caller's thresholds and
            # tolerances, already folded into success_flags. Attempt 0 is
            # the one seeded from the initial angles, so it is usually the
            # nearest, but it wins on distance like any other attempt.
            solved = np.where(success_flags[i])[0]
            if solved.size:
                distances = np.linalg.norm(
                    solutions[i, solved] - init_angles[i], axis=1)
                best_idx = solved[np.argmin(distances)]
            else:
                best_idx = np.argmin(errors[i])
            best_indices.append(best_idx)
        best_indices = np.array(best_indices)
    else:
        best_indices = np.argmin(errors, axis=1)

    target_indices = np.arange(n_targets)
    best_solutions = solutions[target_indices, best_indices]
    best_success = success_flags[target_indices, best_indices]
    best_errors = errors[target_indices, best_indices]

    return best_solutions, best_success, best_errors


def _reject_multi_dof_joints(link_list):
    """Raise if a joint of ``link_list`` has more than one degree of freedom.

    The differentiable FK models every joint as one scalar value about or
    along one axis, so a planar or floating joint in the chain cannot be
    represented. Without this check it fails later inside numpy with a
    message that does not name the joint.

    Raises
    ------
    ValueError
        Naming the first such joint.
    """
    for link in link_list:
        joint = getattr(link, 'joint', None)
        dof = getattr(joint, 'joint_dof', 1)
        if dof > 1:
            raise ValueError(
                "joint '{}' of link '{}' is a {} with {} degrees of "
                'freedom, and batch inverse kinematics / differentiable FK '
                'support single-DoF joints only. Leave it out of link_list '
                "(it is then held at its current value), or, for a moving "
                "base, use batch_inverse_kinematics(use_base='planar' or "
                "'6dof') instead.".format(
                    getattr(joint, 'name', None), getattr(link, 'name', None),
                    type(joint).__name__, dof))


def extract_fk_parameters(robot_model, link_list, move_target):
    """Extract FK parameters from a robot model for differentiable computation.

    This function extracts all static transforms and joint information needed
    to implement FK in a differentiable way, enabling autodiff support.

    Parameters
    ----------
    robot_model : RobotModel
        Robot model.
    link_list : list
        List of links in the kinematic chain.
    move_target : CascadedCoords
        End effector coordinates.

    Returns
    -------
    dict
        Dictionary containing:
        - 'n_joints': Number of joints
        - 'link_translations': Static translations for each link (n_joints, 3)
        - 'link_rotations': Static rotations for each link (n_joints, 3, 3)
        - 'joint_axes': Joint rotation axes (n_joints, 3)
        - 'joint_types': Joint types (list of str)
        - 'joint_limits_lower': Lower joint limits (n_joints,)
        - 'joint_limits_upper': Upper joint limits (n_joints,)
        - 'base_position': Base link world position (3,)
        - 'base_rotation': Base link world rotation (3, 3)
        - 'ee_offset_position': End effector offset from last link (3,)
        - 'ee_offset_rotation': End effector offset rotation (3, 3)

    Examples
    --------
    >>> from skrobot.kinematics.differentiable import extract_fk_parameters
    >>> fk_params = extract_fk_parameters(robot, link_list, move_target)
    >>> print(fk_params['n_joints'])
    7
    """
    _reject_multi_dof_joints(link_list)
    n_joints = len(link_list)

    # Save original joint angles
    original_angles = [link.joint.joint_angle() for link in link_list]

    # Extract mimic joint information
    # For each joint, store (parent_index, multiplier, offset) if it's a mimic joint
    # parent_index is -1 if not a mimic joint
    mimic_info = []
    joint_name_to_index = {}

    # First pass: build joint name to index mapping
    for i, link in enumerate(link_list):
        joint_name_to_index[link.joint.name] = i

    # Second pass: identify mimic joints
    for i, link in enumerate(link_list):
        joint = link.joint
        if hasattr(joint, 'mimic') and joint.mimic is not None:
            parent_joint = joint.mimic.get('joint')
            if parent_joint is not None and parent_joint.name in joint_name_to_index:
                parent_idx = joint_name_to_index[parent_joint.name]
                multiplier = joint.mimic.get('multiplier', 1.0)
                offset = joint.mimic.get('offset', 0.0)
                mimic_info.append((parent_idx, multiplier, offset))
            else:
                mimic_info.append((-1, 1.0, 0.0))
        else:
            mimic_info.append((-1, 1.0, 0.0))

    # Determine reference angles for each joint.
    # Use 0 if valid, otherwise use the closest limit.
    # This is needed because some joints (e.g., Panda joint4) have limits
    # that don't include 0.
    ref_angles = []
    joint_limits_lower = []
    joint_limits_upper = []
    joint_limits_unbounded = []
    joint_names = []

    for i, link in enumerate(link_list):
        joint = link.joint

        # Get joint limits
        min_angle = getattr(joint, 'min_angle', None)
        max_angle = getattr(joint, 'max_angle', None)

        # A continuous joint has no limits of its own. The solver still
        # needs a box, so it gets one half a turn wide; where the box sits
        # is decided per solve, around the seed, by _seed_centred_limits.
        unbounded = (min_angle is None or not np.isfinite(min_angle)
                     or max_angle is None or not np.isfinite(max_angle))
        if min_angle is None or not np.isfinite(min_angle):
            min_angle = -np.pi
        if max_angle is None or not np.isfinite(max_angle):
            max_angle = np.pi

        joint_limits_lower.append(min_angle)
        joint_limits_upper.append(max_angle)
        joint_limits_unbounded.append(unbounded)
        joint_names.append(getattr(joint, 'name', None))

        # For mimic joints, ref_angle is computed from parent's ref_angle
        parent_idx, multiplier, offset = mimic_info[i]
        if parent_idx >= 0:
            # Mimic joint: ref_angle = parent_ref * multiplier + offset
            parent_ref = ref_angles[parent_idx]
            ref_angle = parent_ref * multiplier + offset
        else:
            # Regular joint: choose reference angle
            if min_angle <= 0 <= max_angle:
                ref_angle = 0.0
            elif 0 < min_angle:
                ref_angle = min_angle
            else:  # max_angle < 0
                ref_angle = max_angle

        ref_angles.append(ref_angle)

    ref_angles = np.array(ref_angles)

    # Set joints to their reference angles
    # Skip mimic joints - they are set automatically when parent joint is set
    for i, link in enumerate(link_list):
        parent_idx, _, _ = mimic_info[i]
        if parent_idx < 0:  # Not a mimic joint
            link.joint.joint_angle(ref_angles[i])

    # Get base link world transform (parent of first link in chain)
    first_link = link_list[0]
    if first_link.parent is not None:
        base_position = first_link.parent.worldpos().copy()
        base_rotation = first_link.parent.worldrot().copy()
    else:
        base_position = np.zeros(3)
        base_rotation = np.eye(3)

    # Extract static transforms for each link using worldcoords()
    # This properly handles fixed links between movable links in link_list.
    # The transforms are computed at the reference configuration.
    link_translations = []
    link_rotations = []
    joint_axes = []
    joint_types = []

    for i, link in enumerate(link_list):
        joint = link.joint

        if i == 0:
            # First link: transform from base (parent of first link)
            from_coords = first_link.parent.worldcoords() if first_link.parent else None
        else:
            # Subsequent links: transform from previous link in list
            from_coords = link_list[i - 1].worldcoords()

        # Compute relative transform at reference configuration.
        link_coords = link.worldcoords()

        if from_coords is not None:
            # Relative transform: from_coords^-1 * link_coords
            rel_coords = from_coords.inverse_transformation().transform(link_coords)
            trans = rel_coords.worldpos().copy()
            rot = rel_coords.worldrot().copy()
        else:
            # No parent, use link's world coordinates directly
            trans = link_coords.worldpos().copy()
            rot = link_coords.worldrot().copy()

        link_translations.append(trans)
        link_rotations.append(rot)

        # Joint info
        joint_axes.append(np.array(joint.axis))
        joint_types.append(joint.joint_type)

    # Get end effector offset from last link
    last_link = link_list[-1]

    # Compute relative transform from last link to move_target at ref config
    rel_coords = last_link.worldcoords().inverse_transformation().transform(
        move_target.worldcoords()
    )
    ee_offset_position = rel_coords.worldpos().copy()
    ee_offset_rotation = rel_coords.worldrot().copy()

    # Restore original angles
    for i, link in enumerate(link_list):
        link.joint.joint_angle(original_angles[i])

    # Convert mimic_info to arrays for JAX compatibility
    mimic_parent_indices = np.array([m[0] for m in mimic_info], dtype=np.int32)
    mimic_multipliers = np.array([m[1] for m in mimic_info])
    mimic_offsets = np.array([m[2] for m in mimic_info])

    # Extract dynamic joint limit table information
    # For each joint, store (target_joint_index, sample_angles, min_angles, max_angles)
    # if it has a joint_min_max_table, otherwise store (-1, None, None, None)
    dynamic_limit_tables = []
    for i, link in enumerate(link_list):
        joint = link.joint
        if (hasattr(joint, 'joint_min_max_table')
                and joint.joint_min_max_table is not None
                and hasattr(joint, 'joint_min_max_target')
                and joint.joint_min_max_target is not None):
            # Find the target joint index
            target_joint = joint.joint_min_max_target
            target_idx = -1
            for j, other_link in enumerate(link_list):
                if other_link.joint == target_joint:
                    target_idx = j
                    break

            if target_idx >= 0:
                table = joint.joint_min_max_table
                table_data = table.get_data_for_differentiable()
                dynamic_limit_tables.append({
                    'dependent_joint_index': i,
                    'target_joint_index': target_idx,
                    'sample_angles': table_data['sample_angles'],
                    'min_angles': table_data['min_angles'],
                    'max_angles': table_data['max_angles'],
                })

    return {
        'n_joints': n_joints,
        'link_translations': np.array(link_translations),
        'link_rotations': np.array(link_rotations),
        'joint_axes': np.array(joint_axes),
        'joint_types': joint_types,
        'joint_limits_lower': np.array(joint_limits_lower),
        'joint_limits_upper': np.array(joint_limits_upper),
        'joint_limits_unbounded': np.array(joint_limits_unbounded, dtype=bool),
        'joint_names': joint_names,
        'ref_angles': ref_angles,
        'base_position': base_position,
        'base_rotation': base_rotation,
        'ee_offset_position': ee_offset_position,
        'ee_offset_rotation': ee_offset_rotation,
        'mimic_parent_indices': mimic_parent_indices,
        'mimic_multipliers': mimic_multipliers,
        'mimic_offsets': mimic_offsets,
        'dynamic_limit_tables': dynamic_limit_tables,
    }


def forward_kinematics(backend, joint_angles, fk_params):
    """Compute forward kinematics using the specified backend.

    This function computes the position and orientation of each link
    in the kinematic chain.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles : array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters from extract_fk_parameters(), containing:
        - 'link_translations': (n_joints, 3)
        - 'link_rotations': (n_joints, 3, 3)
        - 'joint_axes': (n_joints, 3)
        - 'base_position': (3,)
        - 'base_rotation': (3, 3)

    Returns
    -------
    positions : array
        Link positions (n_joints, 3).
    rotations : array
        Link rotations (n_joints, 3, 3).

    Examples
    --------
    >>> from skrobot.backend import get_backend
    >>> from skrobot.kinematics.differentiable import extract_fk_parameters
    >>> backend = get_backend('jax')
    >>> fk_params = extract_fk_parameters(robot, link_list, move_target)
    >>> q = backend.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    >>> positions, rotations = forward_kinematics(backend, q, fk_params)
    """
    n_joints = fk_params['n_joints']
    translations = backend.array(fk_params['link_translations'])
    local_rotations = backend.array(fk_params['link_rotations'])
    axes = backend.array(fk_params['joint_axes'])
    base_pos = backend.array(fk_params['base_position'])
    base_rot = backend.array(fk_params['base_rotation'])
    ref_angles = backend.array(fk_params['ref_angles'])

    # Handle mimic joints: compute effective joint angles
    # For mimic joints, angle = parent_angle * multiplier + offset
    mimic_parent_indices = fk_params.get('mimic_parent_indices')
    # Check if any mimic joints exist (using numpy, before JAX tracing)
    has_mimic_joints = (mimic_parent_indices is not None
                        and np.any(np.asarray(mimic_parent_indices) >= 0))
    if has_mimic_joints:
        mimic_multipliers = backend.array(fk_params['mimic_multipliers'])
        mimic_offsets = backend.array(fk_params['mimic_offsets'])

        # Create effective joint angles array
        # For non-mimic joints (parent_index == -1), use original angle
        # For mimic joints, compute from parent
        effective_angles = []
        for i in range(n_joints):
            parent_idx = mimic_parent_indices[i]
            if parent_idx >= 0:
                # Mimic joint: angle = parent_angle * multiplier + offset
                parent_angle = joint_angles[parent_idx]
                effective_angle = parent_angle * mimic_multipliers[i] + mimic_offsets[i]
                effective_angles.append(effective_angle)
            else:
                # Regular joint
                effective_angles.append(joint_angles[i])
        joint_angles = backend.stack(effective_angles)

    positions = []
    rotations = []

    current_pos = base_pos
    current_rot = base_rot

    joint_types = fk_params['joint_types']

    for i in range(n_joints):
        # Apply link static transform (computed at reference configuration)
        current_pos = current_pos + backend.matmul(current_rot, translations[i])
        current_rot = backend.matmul(current_rot, local_rotations[i])

        # Apply joint motion as delta from reference angle
        # The static transforms include the reference configuration, so we apply
        # only the difference (joint_angles[i] - ref_angles[i])
        delta_angle = joint_angles[i] - ref_angles[i]

        if joint_types[i] == 'prismatic':
            # Prismatic joint: translate along axis
            current_pos = current_pos + backend.matmul(current_rot, axes[i] * delta_angle)
        else:
            # Revolute joint: rotate around axis
            joint_rot = _rodrigues_rotation(backend, axes[i], delta_angle)
            current_rot = backend.matmul(current_rot, joint_rot)

        positions.append(current_pos)
        rotations.append(current_rot)

    return backend.stack(positions), backend.stack(rotations)


def forward_kinematics_ee(backend, joint_angles, fk_params):
    """Compute end-effector pose using the specified backend.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles : array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters from extract_fk_parameters().

    Returns
    -------
    position : array
        End-effector position (3,).
    rotation : array
        End-effector rotation matrix (3, 3).

    Examples
    --------
    >>> backend = get_backend('jax')
    >>> pos, rot = forward_kinematics_ee(backend, q, fk_params)
    """
    positions, rotations = forward_kinematics(backend, joint_angles, fk_params)

    # Apply end-effector offset if present
    ee_pos = positions[-1]
    ee_rot = rotations[-1]

    if 'ee_offset_position' in fk_params:
        ee_offset_pos = backend.array(fk_params['ee_offset_position'])
        ee_offset_rot = backend.array(fk_params['ee_offset_rotation'])

        ee_pos = ee_pos + backend.matmul(ee_rot, ee_offset_pos)
        ee_rot = backend.matmul(ee_rot, ee_offset_rot)

    return ee_pos, ee_rot


def compute_jacobian_analytical(backend, joint_angles, fk_params):
    """Compute position Jacobian analytically (no autodiff).

    This is faster than compute_jacobian() for backends without
    efficient autodiff (e.g., NumPy with numerical differentiation).

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles : array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters from extract_fk_parameters().

    Returns
    -------
    jacobian : array
        Position Jacobian matrix (3, n_joints).
    ee_position : array
        End-effector position (3,).
    ee_rotation : array
        End-effector rotation matrix (3, 3).
    """
    n_joints = fk_params['n_joints']
    translations = backend.array(fk_params['link_translations'])
    local_rotations = backend.array(fk_params['link_rotations'])
    axes = backend.array(fk_params['joint_axes'])
    base_pos = backend.array(fk_params['base_position'])
    base_rot = backend.array(fk_params['base_rotation'])
    ref_angles = backend.array(fk_params['ref_angles'])
    joint_types = fk_params['joint_types']

    # Handle mimic joints: compute effective joint angles
    mimic_parent_indices = fk_params.get('mimic_parent_indices')
    if mimic_parent_indices is not None:
        mimic_multipliers = backend.array(fk_params['mimic_multipliers'])
        mimic_offsets = backend.array(fk_params['mimic_offsets'])

        # Create effective joint angles array
        effective_angles = []
        for i in range(n_joints):
            parent_idx = mimic_parent_indices[i]
            if parent_idx >= 0:
                # Mimic joint: angle = parent_angle * multiplier + offset
                parent_angle = joint_angles[parent_idx]
                effective_angle = parent_angle * mimic_multipliers[i] + mimic_offsets[i]
                effective_angles.append(effective_angle)
            else:
                # Regular joint
                effective_angles.append(joint_angles[i])
        joint_angles = backend.stack(effective_angles)

    positions = []
    z_axes = []

    current_pos = base_pos
    current_rot = base_rot

    for i in range(n_joints):
        # Apply link static transform
        current_pos = current_pos + backend.matmul(current_rot, translations[i])
        current_rot = backend.matmul(current_rot, local_rotations[i])

        # Store position and z-axis before joint motion
        positions.append(current_pos)
        z_axes.append(backend.matmul(current_rot, axes[i]))

        # Apply joint motion as delta from reference angle
        delta_angle = joint_angles[i] - ref_angles[i]
        if joint_types[i] == 'prismatic':
            # Prismatic joint: translate along axis
            current_pos = current_pos + backend.matmul(current_rot, axes[i] * delta_angle)
        else:
            # Revolute joint: rotate around axis
            joint_rot = _rodrigues_rotation(backend, axes[i], delta_angle)
            current_rot = backend.matmul(current_rot, joint_rot)

    # Apply end-effector offset
    ee_offset_pos = backend.array(fk_params['ee_offset_position'])
    ee_offset_rot = backend.array(fk_params['ee_offset_rotation'])
    ee_pos = current_pos + backend.matmul(current_rot, ee_offset_pos)
    ee_rot = backend.matmul(current_rot, ee_offset_rot)

    # Compute Jacobian
    # For revolute joints: J[:, i] = z_i × (p_ee - p_i)
    # For prismatic joints: J[:, i] = z_i (axis direction)
    J = backend.zeros((3, n_joints))
    for i in range(n_joints):
        z = z_axes[i]
        if joint_types[i] == 'prismatic':
            # Prismatic: Jacobian column is the axis direction
            if backend.name == 'jax':
                J = J.at[:, i].set(z)
            else:
                J[:, i] = z
        else:
            # Revolute: Jacobian column is z × r
            r = ee_pos - positions[i]
            cross_prod = backend.cross(z, r)
            if backend.name == 'jax':
                J = J.at[:, i].set(cross_prod)
            else:
                J[:, i] = cross_prod

    return J, ee_pos, ee_rot


def compute_jacobian_analytical_batch(joint_angles_batch, fk_params):
    """Compute position Jacobian analytically for a batch of configurations.

    This is a NumPy-optimized batch implementation that processes all
    configurations in parallel using vectorized operations.

    Parameters
    ----------
    joint_angles_batch : np.ndarray
        Joint angles (batch_size, n_joints).
    fk_params : dict
        FK parameters from extract_fk_parameters().

    Returns
    -------
    jacobians : np.ndarray
        Position Jacobian matrices (batch_size, 3, n_joints).
    ee_positions : np.ndarray
        End-effector positions (batch_size, 3).
    ee_rotations : np.ndarray
        End-effector rotation matrices (batch_size, 3, 3).
    """
    import numpy as np

    batch_size = joint_angles_batch.shape[0]
    n_joints = fk_params['n_joints']
    translations = np.asarray(fk_params['link_translations'])
    local_rotations = np.asarray(fk_params['link_rotations'])
    axes = np.asarray(fk_params['joint_axes'])
    base_pos = np.asarray(fk_params['base_position'])
    base_rot = np.asarray(fk_params['base_rotation'])
    ref_angles = np.asarray(fk_params['ref_angles'])
    ee_offset_pos = np.asarray(fk_params['ee_offset_position'])
    ee_offset_rot = np.asarray(fk_params['ee_offset_rotation'])
    joint_types = fk_params['joint_types']

    # Handle mimic joints: compute effective joint angles
    mimic_parent_indices = fk_params.get('mimic_parent_indices')
    if mimic_parent_indices is not None:
        mimic_multipliers = np.asarray(fk_params['mimic_multipliers'])
        mimic_offsets = np.asarray(fk_params['mimic_offsets'])

        # Create effective joint angles array
        effective_angles = joint_angles_batch.copy()
        for i in range(n_joints):
            parent_idx = mimic_parent_indices[i]
            if parent_idx >= 0:
                # Mimic joint: angle = parent_angle * multiplier + offset
                effective_angles[:, i] = (
                    joint_angles_batch[:, parent_idx] * mimic_multipliers[i]
                    + mimic_offsets[i]
                )
        joint_angles_batch = effective_angles

    # Initialize batch arrays
    # current_pos: (batch_size, 3)
    # current_rot: (batch_size, 3, 3)
    current_pos = np.tile(base_pos, (batch_size, 1))
    current_rot = np.tile(base_rot, (batch_size, 1, 1))

    # Store positions and z-axes for Jacobian computation
    positions = np.zeros((n_joints, batch_size, 3))
    z_axes = np.zeros((n_joints, batch_size, 3))

    for i in range(n_joints):
        # Apply link static transform
        # current_pos += current_rot @ translations[i]
        current_pos = current_pos + np.einsum('bij,j->bi', current_rot, translations[i])
        # current_rot = current_rot @ local_rotations[i]
        current_rot = np.einsum('bij,jk->bik', current_rot, local_rotations[i])

        # Store position and z-axis before joint motion
        positions[i] = current_pos
        # z_axes[i] = current_rot @ axes[i]
        z_axes[i] = np.einsum('bij,j->bi', current_rot, axes[i])

        # Apply joint motion as delta from reference angle (batched)
        delta = joint_angles_batch[:, i] - ref_angles[i]  # (batch_size,)
        axis = axes[i]  # (3,)

        if joint_types[i] == 'prismatic':
            # Prismatic joint: translate along axis
            # current_pos += current_rot @ (axis * delta)
            axis_scaled = axis[None, :] * delta[:, None]  # (batch_size, 3)
            current_pos = current_pos + np.einsum('bij,bj->bi', current_rot, axis_scaled)
        else:
            # Revolute joint: rotate around axis
            # Rodrigues formula: R = I + sin(θ)K + (1-cos(θ))K²
            # where K is skew-symmetric matrix of axis
            K = skew_symmetric_matrix(axis)
            K2 = K @ K

            sin_theta = np.sin(delta)[:, None, None]  # (batch_size, 1, 1)
            cos_theta = np.cos(delta)[:, None, None]
            I = np.eye(3)

            # joint_rot: (batch_size, 3, 3)
            joint_rot = I + sin_theta * K + (1 - cos_theta) * K2

            # current_rot = current_rot @ joint_rot
            current_rot = np.einsum('bij,bjk->bik', current_rot, joint_rot)

    # Apply end-effector offset
    ee_pos = current_pos + np.einsum('bij,j->bi', current_rot, ee_offset_pos)
    ee_rot = np.einsum('bij,jk->bik', current_rot, ee_offset_rot)

    # Compute Jacobian
    # For revolute joints: J[:, :, i] = z_i × (p_ee - p_i)
    # For prismatic joints: J[:, :, i] = z_i (axis direction)
    jacobians = np.zeros((batch_size, 3, n_joints))
    for i in range(n_joints):
        z = z_axes[i]  # (batch_size, 3)
        if joint_types[i] == 'prismatic':
            # Prismatic: Jacobian column is the axis direction
            jacobians[:, :, i] = z
        else:
            # Revolute: Jacobian column is z × r
            r = ee_pos - positions[i]  # (batch_size, 3)
            cross = np.cross(z, r)
            jacobians[:, :, i] = cross

    return jacobians, ee_pos, ee_rot


def compute_jacobian(backend, joint_angles, fk_params, link_index: int = -1):
    """Compute Jacobian matrix using automatic differentiation.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles : array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters from extract_fk_parameters().
    link_index : int
        Index of the link to compute Jacobian for. -1 for end-effector.

    Returns
    -------
    jacobian : array
        Jacobian matrix (3, n_joints) for position only.

    Examples
    --------
    >>> backend = get_backend('jax')
    >>> J = compute_jacobian(backend, q, fk_params)
    >>> # J is (3, 7) for 7-DOF arm
    """
    def position_fn(q):
        positions, _ = forward_kinematics(backend, q, fk_params)
        return positions[link_index]

    jac_fn = backend.jacobian(position_fn)
    return jac_fn(joint_angles)


def compute_full_jacobian(backend, joint_angles, fk_params, link_index: int = -1):
    """Compute full 6-DOF Jacobian (position + orientation).

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles : array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters from extract_fk_parameters().
    link_index : int
        Index of the link. -1 for end-effector.

    Returns
    -------
    jacobian : array
        Full Jacobian matrix (6, n_joints).
        First 3 rows are linear velocity, last 3 are angular velocity.
    """
    def pose_fn(q):
        positions, rotations = forward_kinematics(backend, q, fk_params)
        pos = positions[link_index]
        rot = rotations[link_index]
        # Return position and rotation in a differentiable form
        # Use rotation matrix columns for orientation representation
        return backend.concatenate([pos, rot[:, 0], rot[:, 1], rot[:, 2]])

    jac_fn = backend.jacobian(pose_fn)
    full_jac = jac_fn(joint_angles)  # (12, n_joints)

    # Extract position Jacobian (first 3 rows) and angular Jacobian (approximation)
    # For proper angular velocity Jacobian, we'd need more complex computation
    pos_jac = full_jac[:3, :]

    # Approximate angular Jacobian from rotation matrix derivatives
    # This is a simplified version - full implementation would use SO(3) math
    rot_jac = full_jac[3:6, :]  # Use first rotation column derivative

    return backend.concatenate([
        backend.expand_dims(pos_jac, 0),
        backend.expand_dims(rot_jac, 0)
    ]).reshape((6, -1))


def solve_ik_gradient_descent(
    backend,
    target_position,
    target_rotation,
    fk_params,
    initial_angles=None,
    max_iterations: int = 100,
    learning_rate: float = 0.1,
    pos_weight: float = 1.0,
    rot_weight: float = 0.1,
    tolerance: float = 1e-6,
):
    """Solve inverse kinematics using gradient descent.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    target_position : array
        Target end-effector position (3,).
    target_rotation : array
        Target end-effector rotation matrix (3, 3).
    fk_params : dict
        FK parameters from extract_fk_parameters().
    initial_angles : array, optional
        Initial joint angles. If None, uses zeros.
    max_iterations : int
        Maximum number of iterations.
    learning_rate : float
        Gradient descent step size.
    pos_weight : float
        Weight for position error.
    rot_weight : float
        Weight for rotation error.
    tolerance : float
        Convergence tolerance.

    Returns
    -------
    joint_angles : array
        Solved joint angles (n_joints,).
    success : bool
        Whether IK converged.
    final_error : float
        Final position error.

    Examples
    --------
    >>> backend = get_backend('jax')
    >>> target_pos = backend.array([0.5, 0.0, 0.5])
    >>> target_rot = backend.eye(3)
    >>> q, success, error = solve_ik_gradient_descent(
    ...     backend, target_pos, target_rot, fk_params
    ... )
    """
    joint_limits_lower = backend.array(fk_params['joint_limits_lower'])
    joint_limits_upper = backend.array(fk_params['joint_limits_upper'])

    if initial_angles is None:
        # Start at middle of joint limits
        initial_angles = (joint_limits_lower + joint_limits_upper) / 2
    else:
        initial_angles = backend.array(initial_angles)

    target_position = backend.array(target_position)
    target_rotation = backend.array(target_rotation)

    # Use SO(3) log rotation error if JAX backend is available
    use_so3_log = backend.name == 'jax'

    def loss_fn(q):
        pos, rot = forward_kinematics_ee(backend, q, fk_params)
        pos_error = backend.sum((pos - target_position) ** 2)
        if use_so3_log:
            # Use SO(3) logarithmic map for rotation error
            rot_err_vec = rotation_error_so3_log(rot, target_rotation)
            rot_error = backend.sum(rot_err_vec ** 2)
        else:
            # Fallback to matrix difference (less accurate for large rotations)
            rot_error = backend.sum((rot - target_rotation) ** 2)
        return pos_weight * pos_error + rot_weight * rot_error

    grad_fn = backend.gradient(loss_fn)

    # Compile for speed if supported
    compiled_loss = backend.compile(loss_fn)
    compiled_grad = backend.compile(grad_fn)

    angles = initial_angles
    prev_loss = float('inf')

    for i in range(max_iterations):
        loss = compiled_loss(angles)
        grad = compiled_grad(angles)

        # Update
        angles = angles - learning_rate * grad

        # Apply joint limits
        angles = backend.clip(angles, joint_limits_lower, joint_limits_upper)

        # Check convergence
        loss_np = float(backend.to_numpy(loss))
        if abs(prev_loss - loss_np) < tolerance:
            break
        prev_loss = loss_np

    # Compute final error
    final_pos, _ = forward_kinematics_ee(backend, angles, fk_params)
    final_error = float(backend.to_numpy(
        backend.sqrt(backend.sum((final_pos - target_position) ** 2))
    ))

    success = final_error < 0.01  # 1cm threshold

    return angles, success, final_error


def batch_forward_kinematics(backend, joint_angles_batch, fk_params):
    """Compute forward kinematics for a batch of configurations.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles_batch : array
        Batch of joint angles (batch_size, n_joints).
    fk_params : dict
        FK parameters from extract_fk_parameters().

    Returns
    -------
    positions : array
        Link positions (batch_size, n_joints, 3).
    rotations : array
        Link rotations (batch_size, n_joints, 3, 3).
    """
    def single_fk(q):
        return forward_kinematics(backend, q, fk_params)

    # Use vmap if available
    batched_fk = backend.vmap(single_fk)
    return batched_fk(joint_angles_batch)


def batch_solve_ik(
    backend,
    target_positions,
    target_rotations,
    fk_params,
    initial_angles=None,
    max_iterations: int = 100,
    learning_rate: float = 0.1,
    pos_weight: float = 1.0,
    rot_weight: float = 0.1,
    pos_threshold: float = 0.001,
):
    """Solve batch IK using gradient descent.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    target_positions : array
        Target positions (batch_size, 3).
    target_rotations : array
        Target rotations (batch_size, 3, 3).
    fk_params : dict
        FK parameters from extract_fk_parameters().
    initial_angles : array, optional
        Initial angles (batch_size, n_joints) or (n_joints,).
    max_iterations : int
        Maximum iterations per solve.
    learning_rate : float
        Gradient descent step size.
    pos_weight : float
        Position error weight.
    rot_weight : float
        Rotation error weight.
    pos_threshold : float
        Position error threshold for success determination.

    Returns
    -------
    solutions : array
        Solved joint angles (batch_size, n_joints).
    success_flags : array
        Success flags (batch_size,).
    errors : array
        Final position errors (batch_size,).
    """
    batch_size = target_positions.shape[0]

    joint_limits_lower = backend.array(fk_params['joint_limits_lower'])
    joint_limits_upper = backend.array(fk_params['joint_limits_upper'])

    if initial_angles is None:
        init = (joint_limits_lower + joint_limits_upper) / 2
        initial_angles = backend.stack([init] * batch_size)
    else:
        initial_angles = backend.array(initial_angles)
        if len(initial_angles.shape) == 1:
            initial_angles = backend.stack([initial_angles] * batch_size)

    target_positions = backend.array(target_positions)
    target_rotations = backend.array(target_rotations)

    def solve_single(init_q, target_pos, target_rot):
        def loss_fn(q):
            pos, rot = forward_kinematics_ee(backend, q, fk_params)
            pos_error = backend.sum((pos - target_pos) ** 2)
            rot_error = backend.sum((rot - target_rot) ** 2)
            return pos_weight * pos_error + rot_weight * rot_error

        grad_fn = backend.gradient(loss_fn)

        q = init_q
        for _ in range(max_iterations):
            grad = grad_fn(q)
            q = q - learning_rate * grad
            q = backend.clip(q, joint_limits_lower, joint_limits_upper)

        final_pos, _ = forward_kinematics_ee(backend, q, fk_params)
        error = backend.sqrt(backend.sum((final_pos - target_pos) ** 2))

        return q, error

    # Vectorize if possible
    if backend.supports_jit:
        batched_solve = backend.vmap(solve_single)
        solutions, errors = batched_solve(
            initial_angles, target_positions, target_rotations
        )
    else:
        # Sequential fallback
        solutions = []
        errors = []
        for i in range(batch_size):
            sol, err = solve_single(
                initial_angles[i], target_positions[i], target_rotations[i]
            )
            solutions.append(sol)
            errors.append(err)
        solutions = backend.stack(solutions)
        errors = backend.stack(errors)

    success_flags = errors < pos_threshold

    return solutions, success_flags, errors


def rotation_error_so3_log_batch_numpy(actual_rot, target_rot, xp=np):
    """Rotation error as the SO(3) logarithm of ``actual^T @ target``.

    The anti-symmetric part of a rotation matrix is ``sin(theta) * axis``,
    which shrinks back towards zero once the error passes a quarter turn
    and vanishes at a half turn. This returns ``theta * axis`` instead, so
    the magnitude is the rotation angle over the whole range.

    Parameters
    ----------
    actual_rot : array
        Current rotation matrices, ``(..., 3, 3)``.
    target_rot : array
        Target rotation matrices, ``(..., 3, 3)``.
    xp : module
        Array module to compute with (``numpy`` or ``jax.numpy``).

    Returns
    -------
    array
        ``(..., 3)`` axis-angle error in the actual (body) frame.
    """
    r = xp.matmul(xp.swapaxes(actual_rot, -1, -2), target_rot)
    vee = 0.5 * xp.stack([
        r[..., 2, 1] - r[..., 1, 2],
        r[..., 0, 2] - r[..., 2, 0],
        r[..., 1, 0] - r[..., 0, 1]
    ], axis=-1)  # sin(theta) * axis
    cos_theta = xp.clip(
        (xp.trace(r, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    sin_theta = xp.linalg.norm(vee, axis=-1)
    theta = xp.arctan2(sin_theta, cos_theta)

    # theta / sin(theta) rescales the anti-symmetric part into the log.
    # Below the guard sin(theta) is either a genuine zero rotation, where
    # the ratio tends to 1 and vee is already the answer, or a half turn,
    # handled separately below.
    safe = sin_theta > 1e-6
    scale = xp.where(safe, theta / xp.where(safe, sin_theta, 1.0), 1.0)
    log = vee * scale[..., None]

    near_pi = xp.logical_and(xp.logical_not(safe), cos_theta < 0)
    if xp is np:
        # NumPy fixes up the few half turns in place.
        if np.any(near_pi):
            log[near_pi] = _half_turn_log(
                r[near_pi], vee[near_pi], theta[near_pi], np)
        return log
    # Traced arrays cannot be indexed by a mask: compute every row.
    return xp.where(near_pi[..., None], _half_turn_log(r, vee, theta, xp),
                    log)


def _half_turn_log(r, vee, theta, xp):
    """SO(3) log of ``r`` near a half turn, where ``vee`` carries no axis.

    Every column of the symmetric part is parallel to the axis then. Either
    sign is a valid logarithm; keep the one the residual anti-symmetric
    part points at so the step stays continuous.
    """
    sym = (r + xp.eye(3)) / 2.0
    col = xp.argmax(xp.diagonal(sym, axis1=-2, axis2=-1), axis=-1)
    axis = xp.take_along_axis(sym, col[..., None, None], axis=-1)[..., 0]
    axis = axis / xp.maximum(
        xp.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    sign = xp.sign(xp.sum(axis * vee, axis=-1))
    sign = xp.where(sign == 0, 1.0, sign)
    return theta[..., None] * axis * sign[..., None]


def _seed_centred_limits(lower, upper, unbounded, seed, n_rows):
    """Box the continuous joints around the seed instead of around zero.

    A joint the URDF declares ``continuous`` has no limits, so the solver
    substitutes half a turn either side of zero. That box makes the solve
    refuse to cross a half turn, and yanks back any joint already sitting
    outside it. Centring the box on the seed removes both: the seed is
    always inside, and the nearer way round is always reachable.

    Parameters
    ----------
    lower, upper : numpy.ndarray
        Per-joint limits, ``(n_opt,)``.
    unbounded : numpy.ndarray
        Boolean mask of the joints with no limits of their own, ``(n_opt,)``.
    seed : numpy.ndarray or None
        Seed angles, ``(n_targets, n_opt)``. ``None`` when the solve starts
        from random angles, in which case there is nothing to centre on.
    n_rows : int
        Number of rows to return.

    Returns
    -------
    tuple of numpy.ndarray
        ``(lower, upper)``, each ``(n_rows, n_opt)``.
    """
    lo = np.broadcast_to(np.asarray(lower, dtype=np.float64),
                         (n_rows, len(lower))).copy()
    hi = np.broadcast_to(np.asarray(upper, dtype=np.float64),
                         (n_rows, len(upper))).copy()
    if seed is None or unbounded is None or not np.any(unbounded):
        return lo, hi
    seed = np.asarray(seed, dtype=np.float64)
    if seed.shape[0] != n_rows:
        raise ValueError(
            "seed has {} rows but {} were expected".format(
                seed.shape[0], n_rows))
    lo[:, unbounded] = seed[:, unbounded] - np.pi
    hi[:, unbounded] = seed[:, unbounded] + np.pi
    return lo, hi


def _retry_seed_angles(row_lower, row_upper, base_seed, attempts_per_pose,
                       random_initial_range, retry_seed):
    """Build the seed angles for every attempt of a batch IK solve.

    Attempt 0 of each pose is the caller's seed, when there is one. The
    retries are drawn either from the joint range at large, or from a
    neighbourhood of that seed.

    Parameters
    ----------
    row_lower, row_upper : numpy.ndarray
        Per-attempt joint box, ``(n_expanded, n_opt)``.
    base_seed : numpy.ndarray or None
        Seed angles per pose, ``(n_targets, n_opt)``, or ``None`` to draw
        every attempt at random.
    attempts_per_pose : int
        Attempts per pose; the rows of the box are grouped by pose.
    random_initial_range : float
        Width of the draw as a fraction of each joint's span, in (0, 1].
    retry_seed : str
        ``'random'`` centres the draw on the middle of each joint's range,
        the way retries have always worked. ``'current'`` centres it on
        the caller's seed instead, so the retries stay in the same region
        of configuration space as the pose the robot is already in.

    Returns
    -------
    numpy.ndarray
        ``(n_expanded, n_opt)`` seed angles.
    """
    if retry_seed not in ('random', 'current'):
        raise ValueError(
            "retry_seed must be 'random' or 'current', got {!r}".format(
                retry_seed))
    span = np.asarray(row_upper, dtype=np.float64) - np.asarray(
        row_lower, dtype=np.float64)
    half = float(random_initial_range) * span / 2.0
    if retry_seed == 'current' and base_seed is not None:
        centre = np.repeat(np.asarray(base_seed, dtype=np.float64),
                           attempts_per_pose, axis=0)
    else:
        centre = (np.asarray(row_lower, dtype=np.float64)
                  + np.asarray(row_upper, dtype=np.float64)) / 2.0
    angles = centre + np.random.uniform(-half, half)
    angles = np.clip(angles, row_lower, row_upper)
    if base_seed is not None:
        angles[::attempts_per_pose] = base_seed
    return angles


def _normalize_axis_tolerance(tolerance):
    """Normalise a per-axis IK tolerance into a length-3 array.

    Parameters
    ----------
    tolerance : sequence of (float or None), or None
        Per-axis tolerance. ``None`` entries, and entries that are not
        strictly positive, mean "no tolerance on this axis".

    Returns
    -------
    numpy.ndarray or None
        ``(3,)`` array of tolerances, or ``None`` when no axis has one.
    """
    if tolerance is None:
        return None
    tol = np.asarray([0.0 if t is None or t <= 0 else float(t)
                      for t in tolerance], dtype=np.float64)
    if not np.any(tol > 0):
        return None
    return tol


def _apply_translation_tolerance(pos_err, target_rot, tol, xp=np):
    """Drop the position error along target axes that are already close enough.

    The error is resolved in the target frame, the axes whose error is
    within ``tol`` are zeroed, and the remainder is rotated back to the
    world frame.

    Parameters
    ----------
    pos_err : array
        World-frame position error, ``(batch, 3)``.
    target_rot : array
        Target rotation matrices, ``(batch, 3, 3)``.
    tol : numpy.ndarray
        Per-axis tolerance, ``(3,)``.
    xp : module
        Array module to compute with (``numpy`` or ``jax.numpy``).

    Returns
    -------
    array
        World-frame position error with the tolerated axes removed.
    """
    local_err = xp.einsum('bji,bj->bi', target_rot, pos_err)
    local_err = xp.where(xp.abs(local_err) <= tol, 0.0, local_err)
    return xp.einsum('bij,bj->bi', target_rot, local_err)


def _apply_rotation_tolerance(rot_err, tol, xp=np):
    """Zero the rotation error components that are already within tolerance.

    Parameters
    ----------
    rot_err : array
        Rotation error in the move target's local frame, ``(batch, 3)``.
    tol : numpy.ndarray
        Per-axis tolerance, ``(3,)``.
    xp : module
        Array module to compute with (``numpy`` or ``jax.numpy``).

    Returns
    -------
    array
        Rotation error with the tolerated axes removed.
    """
    return xp.where(xp.abs(rot_err) <= tol, 0.0, rot_err)


def _create_dynamic_limit_clipper_numpy(fk_params, non_mimic_indices):
    """Create a function that applies dynamic joint limit clipping in NumPy.

    Parameters
    ----------
    fk_params : dict
        FK parameters containing dynamic_limit_tables.
    non_mimic_indices : numpy.ndarray
        Indices of non-mimic joints in the full joint array.

    Returns
    -------
    callable or None
        Function that applies dynamic limits, or None if no dynamic limits.
    """
    dynamic_tables = fk_params.get('dynamic_limit_tables', [])

    if not dynamic_tables:
        return None

    # Build a mapping from full joint index to non-mimic index
    full_to_opt = {int(full_idx): opt_idx
                   for opt_idx, full_idx in enumerate(non_mimic_indices)}

    # Preprocess the dynamic limit tables
    limit_infos = []
    for table in dynamic_tables:
        dep_idx = table['dependent_joint_index']
        tgt_idx = table['target_joint_index']

        # Check if both joints are in the optimization variables
        if dep_idx not in full_to_opt or tgt_idx not in full_to_opt:
            continue

        dep_opt_idx = full_to_opt[dep_idx]
        tgt_opt_idx = full_to_opt[tgt_idx]

        limit_infos.append({
            'dep_opt_idx': dep_opt_idx,
            'tgt_opt_idx': tgt_opt_idx,
            'sample_angles': table['sample_angles'],
            'min_angles': table['min_angles'],
            'max_angles': table['max_angles'],
        })

    if not limit_infos:
        return None

    # Find the feasible boundary for target joint (where max >= min)
    def find_feasible_target_range(sample_angles, min_angles, max_angles):
        """Find range of target angles where dependent joint has valid limits."""
        feasibility = max_angles >= min_angles
        feasible_indices = np.where(feasibility)[0]
        if len(feasible_indices) == 0:
            # No feasible region at all - use center
            return sample_angles[len(sample_angles) // 2], \
                   sample_angles[len(sample_angles) // 2]
        return sample_angles[feasible_indices[0]], \
               sample_angles[feasible_indices[-1]]

    # Precompute feasible ranges
    feasible_ranges = []
    for info in limit_infos:
        target_min, target_max = find_feasible_target_range(
            info['sample_angles'], info['min_angles'], info['max_angles'])
        feasible_ranges.append((target_min, target_max))

    def apply_dynamic_limits(opt_angles):
        """Apply dynamic joint limits based on target joint angles.

        Parameters
        ----------
        opt_angles : numpy.ndarray
            Optimization variables (batch, n_opt).

        Returns
        -------
        numpy.ndarray
            Clipped optimization variables.
        """
        result = opt_angles.copy()

        # Iterate until convergence for bidirectional dependencies
        # (e.g., joint A depends on joint B AND joint B depends on joint A)
        max_iterations = 10
        tolerance = 1e-8

        for _ in range(max_iterations):
            prev_result = result.copy()

            for i, info in enumerate(limit_infos):
                dep_idx = info['dep_opt_idx']
                tgt_idx = info['tgt_opt_idx']
                sample_angles = info['sample_angles']
                min_angles = info['min_angles']
                max_angles = info['max_angles']

                # First, clip target joint to feasible range
                target_min, target_max = feasible_ranges[i]
                result[:, tgt_idx] = np.clip(
                    result[:, tgt_idx], target_min, target_max)

                # Get target joint angles for all batch elements
                target_angles = result[:, tgt_idx]

                # Compute dynamic limits for each batch element using np.interp
                dynamic_min = np.interp(target_angles, sample_angles, min_angles)
                dynamic_max = np.interp(target_angles, sample_angles, max_angles)

                # Clip the dependent joint
                result[:, dep_idx] = np.clip(
                    result[:, dep_idx], dynamic_min, dynamic_max)

            # Check convergence
            if np.allclose(result, prev_result, atol=tolerance):
                break

        return result

    return apply_dynamic_limits


def create_dynamic_limit_mask(fk_params, angles):
    """Create a mask indicating which samples satisfy dynamic joint limits.

    This function checks if each joint angle configuration satisfies all
    dynamic joint limit constraints (joint limit tables).

    Parameters
    ----------
    fk_params : dict
        FK parameters containing dynamic_limit_tables.
    angles : numpy.ndarray
        Joint angles array of shape (n_samples, n_joints).

    Returns
    -------
    numpy.ndarray
        Boolean mask of shape (n_samples,). True means the sample
        satisfies all dynamic constraints.

    Examples
    --------
    >>> mask = create_dynamic_limit_mask(fk_params, angles)
    >>> valid_angles = angles[mask]
    """
    dynamic_tables = fk_params.get('dynamic_limit_tables', [])

    if not dynamic_tables:
        # No dynamic constraints, all samples are valid
        return np.ones(len(angles), dtype=bool)

    mask = np.ones(len(angles), dtype=bool)

    for table in dynamic_tables:
        dep_idx = table['dependent_joint_index']
        tgt_idx = table['target_joint_index']
        sample_angles = table['sample_angles']
        min_angles = table['min_angles']
        max_angles = table['max_angles']

        # Get target and dependent joint angles
        target_angles = angles[:, tgt_idx]
        dependent_angles = angles[:, dep_idx]

        # Compute dynamic limits using interpolation
        dynamic_min = np.interp(target_angles, sample_angles, min_angles)
        dynamic_max = np.interp(target_angles, sample_angles, max_angles)

        # Check if dependent joint is within limits
        within_limits = (dependent_angles >= dynamic_min) & (dependent_angles <= dynamic_max)
        mask &= within_limits

    return mask


def _build_union_joint_mapping(link_lists, fk_params_list):
    """Build a union joint space across multiple IK tasks.

    For multi-end-effector batch IK, each task has its own kinematic chain
    (``link_list``) with its own non-mimic joints. The optimization variables
    are the union (in joint-object identity) of all non-mimic joints across
    tasks. This helper builds that union and the per-task index mappings.

    Parameters
    ----------
    link_lists : list of list
        ``link_lists[t]`` is the link list for task ``t``. Each link has a
        ``.joint`` attribute whose object identity is used for deduplication.
    fk_params_list : list of dict
        ``fk_params_list[t]`` is the FK parameter dict for task ``t``.

    Returns
    -------
    dict
        Dictionary with keys:

        - ``'task_mappings'``: list of ``np.ndarray[n_opt_task]``. For task t,
          ``task_mappings[t][k]`` is the union opt index corresponding to the
          task's k-th non-mimic joint.
        - ``'task_non_mimic_indices'``: list of ``np.ndarray[n_opt_task]``.
          Indices into the task's own link_list (i.e. into fk_params['n_joints']).
        - ``'union_n_opt'``: int, size of the union optimization space.
        - ``'union_joint_limits_lower'``: ``np.ndarray[union_n_opt]``.
        - ``'union_joint_limits_upper'``: ``np.ndarray[union_n_opt]``.
        - ``'union_joint_refs'``: list of joint objects (length union_n_opt).
          Exposed for callers that need to map back to the robot's joint list.
    """
    union_joint_refs = []
    union_joint_limits_lower = []
    union_joint_limits_upper = []
    union_max_velocities = []
    seen = {}  # id(joint_obj) -> union index
    task_mappings = []
    task_non_mimic_indices = []
    for link_list, fk_params in zip(link_lists, fk_params_list):
        n_joints = fk_params['n_joints']
        mimic_parent_indices = fk_params.get(
            'mimic_parent_indices',
            np.array([-1] * n_joints, dtype=np.int32))
        non_mimic = np.array(
            [i for i in range(n_joints) if mimic_parent_indices[i] < 0],
            dtype=np.int32)
        mapping = np.zeros(len(non_mimic), dtype=np.int32)
        for k, full_idx in enumerate(non_mimic):
            joint = link_list[int(full_idx)].joint
            key = id(joint)
            if key in seen:
                mapping[k] = seen[key]
                # Limits: take the tighter bound if multiple tasks reference
                # the same joint and disagree (shouldn't happen unless the
                # model is inconsistent, but be defensive).
                uidx = seen[key]
                lo = fk_params['joint_limits_lower'][int(full_idx)]
                hi = fk_params['joint_limits_upper'][int(full_idx)]
                if lo > union_joint_limits_lower[uidx]:
                    union_joint_limits_lower[uidx] = lo
                if hi < union_joint_limits_upper[uidx]:
                    union_joint_limits_upper[uidx] = hi
            else:
                uidx = len(union_joint_refs)
                seen[key] = uidx
                union_joint_refs.append(joint)
                union_joint_limits_lower.append(
                    fk_params['joint_limits_lower'][int(full_idx)])
                union_joint_limits_upper.append(
                    fk_params['joint_limits_upper'][int(full_idx)])
                mv = getattr(joint, 'max_joint_velocity', np.inf)
                if isinstance(mv, (list, tuple, np.ndarray)):
                    mv = float(np.asarray(mv).flat[0])
                mv = float(mv)
                # Fixed joints carry max_joint_velocity=0; treat as
                # unconstrained so the per-step gain scaling doesn't
                # collapse the IK step to zero.
                if mv <= 0.0:
                    mv = float(np.inf)
                union_max_velocities.append(mv)
                mapping[k] = uidx
        task_mappings.append(mapping)
        task_non_mimic_indices.append(non_mimic)
    lower = np.asarray(union_joint_limits_lower, dtype=np.float64)
    upper = np.asarray(union_joint_limits_upper, dtype=np.float64)
    max_vels = np.asarray(union_max_velocities, dtype=np.float64)
    # After tightening, detect cross-task limit disagreement that inverts
    # a joint's range. If lo > hi, the joint is infeasible under the shared
    # constraint and np.clip would silently collapse all iterates onto a
    # corner — report it instead.
    inverted = lower > upper
    if np.any(inverted):
        bad = [
            "{} ([{:.4f}, {:.4f}])".format(
                union_joint_refs[i].name, lower[i], upper[i])
            for i in np.where(inverted)[0]
        ]
        raise ValueError(
            "Inconsistent joint limits across tasks for shared joint(s): "
            + ", ".join(bad))
    return {
        'task_mappings': task_mappings,
        'task_non_mimic_indices': task_non_mimic_indices,
        'union_n_opt': len(union_joint_refs),
        'union_joint_limits_lower': lower,
        'union_joint_limits_upper': upper,
        'union_max_velocities': max_vels,
        'union_joint_refs': union_joint_refs,
    }


def _create_numpy_optimized_solver(fk_params):
    """Create an optimized batch IK solver using pure NumPy with Jacobian method.

    This uses the analytical geometric Jacobian with damped least-squares,
    matching the JAX Jacobian solver but implemented in batched NumPy.
    """
    n_joints = fk_params['n_joints']

    # Identify non-mimic joints using helper
    (mimic_parent_indices, mimic_multipliers, mimic_offsets,
     non_mimic_indices, n_opt) = _get_mimic_joint_info(fk_params)

    joint_limits_lower = fk_params['joint_limits_lower'][non_mimic_indices]
    joint_limits_upper = fk_params['joint_limits_upper'][non_mimic_indices]
    unbounded_opt = fk_params.get(
        'joint_limits_unbounded',
        np.zeros(len(joint_limits_lower), dtype=bool))[non_mimic_indices]

    # Create dynamic limit clipper if there are dynamic limits
    dynamic_clipper = _create_dynamic_limit_clipper_numpy(fk_params, non_mimic_indices)

    def _expand_to_full_angles_batch(opt_angles_batch):
        """Expand optimization variables to full joint angles (batched)."""
        batch_size = opt_angles_batch.shape[0]
        full_angles = np.zeros((batch_size, n_joints))

        # Fill non-mimic joints
        full_angles[:, non_mimic_indices] = opt_angles_batch

        # Fill mimic joints
        for i in range(n_joints):
            parent_idx = mimic_parent_indices[i]
            if parent_idx >= 0:
                full_angles[:, i] = (
                    full_angles[:, parent_idx] * mimic_multipliers[i] + mimic_offsets[i]
                )

        return full_angles

    def solve(target_positions, target_rotations,
              initial_angles=None,
              max_iterations=30,
              damping=0.01,
              pos_threshold=0.001,
              rot_threshold=0.1,
              position_mask=True,
              rotation_mask=True,
              rotation_mirror=None,
              translation_tolerance=None,
              rotation_tolerance=None,
              attempts_per_pose=1,
              random_initial_range=0.7,
              retry_seed='random',
              use_current_angles=True,
              select_closest_to_initial=False,
              joint_weights=None,
              return_all_attempts=False,
              **kwargs):
        """Solve batch IK using Jacobian-based damped least-squares in NumPy.

        Parameters
        ----------
        target_positions : array-like
            Target positions (N, 3).
        target_rotations : array-like
            Target rotation matrices (N, 3, 3).
        initial_angles : array-like, optional
            Initial joint angles.
        max_iterations : int
            Maximum iterations (default 30).
        damping : float
            Damping factor for least squares (default 0.01).
        pos_threshold : float
            Position error threshold for success.
        rot_threshold : float
            Rotation error threshold for success.
        joint_weights : array-like of shape (n_opt,), optional
            Per-opt-variable weights in the damped least-squares update.
            Larger entries make the corresponding opt variable "lighter"
            (preferred for motion); smaller entries make it "heavier"
            (discouraged). None (default) is uniform weighting (identity).
            Applied as ``δq = W J^T (J W J^T + λI)^{-1} e``.
        translation_tolerance : sequence of 3 floats or None
            Per-axis position tolerance, in metres, measured along the
            target frame's own axes. An axis whose error is within its
            tolerance is treated as reached.
        rotation_tolerance : sequence of 3 floats or None
            Per-axis rotation tolerance, in radians, measured in the move
            target's local frame. An axis whose error is within its
            tolerance is treated as reached.
        random_initial_range : float
            Width of a retry's draw as a fraction of each joint's span.
        retry_seed : str
            ``'random'`` draws retries from the middle of the joint range,
            ``'current'`` draws them around the caller's seed.
        position_mask, rotation_mask, rotation_mirror, attempts_per_pose,
        use_current_angles, select_closest_to_initial : same as JAX solver.
        return_all_attempts : bool
            If True, append a fourth return value: a dict with the result
            of *every* attempt, keyed ``'solutions'``
            ``(n_targets, attempts_per_pose, n_cols)``, ``'success'`` and
            ``'errors'`` ``(n_targets, attempts_per_pose)``. The first three
            return values are unchanged.
        """
        target_positions = np.asarray(target_positions)
        target_rotations = np.asarray(target_rotations)

        if target_positions.ndim == 1:
            target_positions = target_positions.reshape(1, 3)
            target_rotations = target_rotations.reshape(1, 3, 3)

        n_targets = target_positions.shape[0]

        # Parse masks
        pos_mask_arr = normalize_axis_mask(position_mask)
        rot_mask_arr = normalize_axis_mask(rotation_mask)

        pos_mask_sum = np.sum(pos_mask_arr)
        rot_mask_sum = np.sum(rot_mask_arr)
        has_pos_constraint = pos_mask_sum > 0
        has_rot_constraint = rot_mask_sum > 0

        trans_tol = _normalize_axis_tolerance(translation_tolerance)
        rot_tol = _normalize_axis_tolerance(rotation_tolerance)

        # Determine active Jacobian rows
        # Position: rows 0,1,2; Rotation: rows 3,4,5
        # For rotation, always include all 3 rows when there's any constraint
        # because masking is done in local frame and rotated to world frame
        active_rows = []
        if has_pos_constraint:
            for i in range(3):
                if pos_mask_arr[i] > 0:
                    active_rows.append(i)
        if has_rot_constraint:
            active_rows.extend([3, 4, 5])
        active_rows = np.array(active_rows, dtype=np.int32)
        n_active = len(active_rows)

        # Create mirror rotation if specified
        mirror_rot = _create_mirror_rotation_matrix(rotation_mirror)

        # Seed angles, in opt-variable order, before anything is expanded.
        base_seed = None
        if initial_angles is not None:
            init_angles = np.asarray(initial_angles)
            if init_angles.ndim == 1:
                init_angles = np.tile(init_angles, (n_targets, 1))
            base_seed = init_angles[:, non_mimic_indices]

        # Handle attempts_per_pose
        n_expanded = n_targets * attempts_per_pose
        seed_for_box = base_seed if (
            base_seed is not None
            and (attempts_per_pose == 1 or use_current_angles)) else None
        row_lower, row_upper = _seed_centred_limits(
            joint_limits_lower, joint_limits_upper, unbounded_opt,
            seed_for_box, n_targets)
        if attempts_per_pose > 1:
            target_positions_expanded = np.repeat(
                target_positions, attempts_per_pose, axis=0)
            target_rotations_expanded = np.repeat(
                target_rotations, attempts_per_pose, axis=0)
            row_lower = np.repeat(row_lower, attempts_per_pose, axis=0)
            row_upper = np.repeat(row_upper, attempts_per_pose, axis=0)

            init_opt_angles = _retry_seed_angles(
                row_lower, row_upper,
                base_seed if use_current_angles else None,
                attempts_per_pose, random_initial_range, retry_seed)
        else:
            target_positions_expanded = target_positions
            target_rotations_expanded = target_rotations

            if base_seed is not None:
                init_opt_angles = base_seed
            else:
                init_opt_angles = np.random.uniform(row_lower, row_upper)

        target_pos = target_positions_expanded
        target_rot = target_rotations_expanded

        # Precompute damping matrix
        damping_eye = damping * np.eye(n_active)

        # Resolve optional per-opt-variable weights for a weighted DLS.
        if joint_weights is None:
            weight_diag = None
        else:
            weight_diag = np.asarray(joint_weights, dtype=np.float64)
            if weight_diag.shape != (n_opt,):
                raise ValueError(
                    "joint_weights must have shape ({},), got {}".format(
                        n_opt, weight_diag.shape))
            if np.any(weight_diag <= 0):
                raise ValueError("joint_weights must be strictly positive")
            if np.allclose(weight_diag, 1.0):
                weight_diag = None  # identity: fast-path to unweighted

        # Jacobian-based damped least-squares optimization loop
        opt_angles = init_opt_angles.copy()

        for iteration in range(max_iterations):
            full_angles = _expand_to_full_angles_batch(opt_angles)

            # Compute Jacobian, position, and rotation for all batch elements
            J_opt, pos, rot = compute_geometric_jacobian_batched_numpy(
                full_angles, fk_params, non_mimic_indices,
                mimic_parent_indices, mimic_multipliers)

            # Build error vector: (batch, 6)
            # Position error
            pos_err = (target_pos - pos) * pos_mask_arr  # (batch, 3)
            if trans_tol is not None:
                pos_err = _apply_translation_tolerance(
                    pos_err, target_rot, trans_tol)

            # Rotation error in local frame, masked, then rotated to world
            if has_rot_constraint:
                rot_err_local = rotation_error_so3_log_batch_numpy(
                    rot, target_rot)  # (batch, 3)

                if mirror_rot is not None:
                    target_rot_m = target_rot @ mirror_rot
                    rot_err_local_m = rotation_error_so3_log_batch_numpy(
                        rot, target_rot_m)

                    # Select mirrored where closer
                    frob_direct = np.sum((target_rot - rot) ** 2, axis=(1, 2))
                    frob_mirror = np.sum((target_rot_m - rot) ** 2, axis=(1, 2))
                    use_mirror = (frob_mirror < 0.8 * frob_direct)[:, None]
                    rot_err_local = np.where(
                        use_mirror, rot_err_local_m, rot_err_local)

                # Mask in local frame, then rotate to world for Jacobian
                rot_err_local_masked = rot_err_local * rot_mask_arr
                if rot_tol is not None:
                    rot_err_local_masked = _apply_rotation_tolerance(
                        rot_err_local_masked, rot_tol)
                rot_err_world = np.einsum(
                    'bij,bj->bi', rot, rot_err_local_masked)
            else:
                rot_err_world = np.zeros_like(pos_err)

            # Full error vector: (batch, 6)
            full_err = np.concatenate([pos_err, rot_err_world], axis=1)

            # Select active rows
            err = full_err[:, active_rows]           # (batch, n_active)
            J = J_opt[:, active_rows, :]             # (batch, n_active, n_opt)

            if weight_diag is None:
                # Damped least squares: Δq = J^T (J J^T + λI)^{-1} e
                JJT = np.matmul(
                    J, np.transpose(J, (0, 2, 1))) + damping_eye
                solved = np.linalg.solve(
                    JJT, err[..., np.newaxis]).squeeze(-1)
                delta_q = np.einsum('bji,bj->bi', J, solved)
            else:
                # Weighted DLS: Δq = W J^T (J W J^T + λI)^{-1} e, where W
                # is the diagonal of per-opt-variable weights. Larger W
                # entries are "lighter" and move more; smaller entries
                # are "heavier" and move less.
                JW = J * weight_diag  # broadcast over columns
                JWJT = np.matmul(
                    JW, np.transpose(J, (0, 2, 1))) + damping_eye
                solved = np.linalg.solve(
                    JWJT, err[..., np.newaxis]).squeeze(-1)
                delta_q = np.einsum('bji,bj->bi', JW, solved)

            opt_angles = opt_angles + delta_q
            opt_angles = np.clip(opt_angles, row_lower, row_upper)

            # Apply dynamic joint limits if present
            if dynamic_clipper is not None:
                opt_angles = dynamic_clipper(opt_angles)

            # Early stopping: every pose has to satisfy both halves of the
            # task, otherwise a pose whose position lands first would stop
            # the loop with its orientation still unsolved.
            converged = np.sum(pos_err ** 2, axis=1) < pos_threshold ** 2
            if has_rot_constraint:
                converged = np.logical_and(
                    converged,
                    np.sum(rot_err_local_masked ** 2, axis=1)
                    < rot_threshold ** 2)
            if np.all(converged):
                break

        # Final clipping to ensure dynamic limits are satisfied
        if dynamic_clipper is not None:
            opt_angles = dynamic_clipper(opt_angles)

        # Final error computation
        full_angles = _expand_to_full_angles_batch(opt_angles)
        pos_final, rot_final = forward_kinematics_ee_batched_numpy(
            full_angles, fk_params)

        # Position error
        if has_pos_constraint:
            pos_err_vec = (target_pos - pos_final) * pos_mask_arr
            if trans_tol is not None:
                pos_err_vec = _apply_translation_tolerance(
                    pos_err_vec, target_rot, trans_tol)
            pos_err_final = np.sqrt(np.sum(pos_err_vec ** 2, axis=1))
        else:
            pos_err_final = np.zeros(n_expanded)

        # Rotation error
        if has_rot_constraint:
            rot_err_local = rotation_error_so3_log_batch_numpy(
                rot_final, target_rot)
            rot_err_masked = rot_err_local * rot_mask_arr
            if rot_tol is not None:
                rot_err_masked = _apply_rotation_tolerance(
                    rot_err_masked, rot_tol)
            rot_err_final = np.sqrt(np.sum(rot_err_masked ** 2, axis=1))

            if mirror_rot is not None:
                target_rot_m = target_rot @ mirror_rot
                rot_err_local_m = rotation_error_so3_log_batch_numpy(
                    rot_final, target_rot_m)
                rot_err_masked_m = rot_err_local_m * rot_mask_arr
                if rot_tol is not None:
                    rot_err_masked_m = _apply_rotation_tolerance(
                        rot_err_masked_m, rot_tol)
                rot_err_m = np.sqrt(np.sum(rot_err_masked_m ** 2, axis=1))
                rot_err_final = np.minimum(rot_err_final, rot_err_m)
        else:
            rot_err_final = np.zeros(n_expanded)

        combined_err = pos_err_final + rot_err_final
        if has_pos_constraint and has_rot_constraint:
            success = (pos_err_final < pos_threshold) & (
                rot_err_final < rot_threshold)
        elif has_pos_constraint:
            success = pos_err_final < pos_threshold
        elif has_rot_constraint:
            success = rot_err_final < rot_threshold
        else:
            success = np.ones(n_expanded, dtype=bool)

        # Select best attempt for each target
        if attempts_per_pose > 1:
            solutions, success_out, errors_out = _select_best_attempts(
                full_angles, success, combined_err, n_targets, attempts_per_pose,
                n_joints, select_closest_to_initial, initial_angles)
        else:
            solutions = full_angles
            success_out = success
            errors_out = combined_err

        if return_all_attempts:
            return solutions, success_out, errors_out, _group_attempts(
                full_angles, success, combined_err, n_targets,
                attempts_per_pose)
        return solutions, success_out, errors_out

    # Attach metadata
    solve.n_joints = n_joints
    solve.joint_limits_lower = fk_params['joint_limits_lower']
    solve.joint_limits_upper = fk_params['joint_limits_upper']
    solve.fk_params = fk_params
    solve.backend_name = 'numpy'

    return solve


def _create_numpy_multi_ee_solver(fk_params_list, union_info):
    """Create a NumPy batch IK solver for multiple end-effectors.

    Each task has its own ``fk_params`` (extracted from its own link_list and
    move_target). Optimization variables live in a shared union joint space
    so that overlapping joints (e.g. a shared torso) are solved jointly.

    The per-iteration update is a weighted damped-least-squares on the stacked
    system ``[J_1; J_2; ...] dq = [e_1; e_2; ...]`` where per-task rows are
    scaled by ``sqrt(task_weights[t])``.

    Parameters
    ----------
    fk_params_list : list of dict
        One entry per task.
    union_info : dict
        Output of :func:`_build_union_joint_mapping`.

    Returns
    -------
    callable
        ``solve(target_positions_list, target_rotations_list, ...) ->
        (solutions_full_union, success, errors)``.
    """
    n_tasks = len(fk_params_list)
    task_mappings = union_info['task_mappings']
    union_n_opt = union_info['union_n_opt']
    joint_limits_lower = union_info['union_joint_limits_lower']
    joint_limits_upper = union_info['union_joint_limits_upper']

    # Per-task mimic info and expansion helpers
    task_info = []
    for t, fk_params in enumerate(fk_params_list):
        (m_parent, m_mult, m_off, non_mimic, n_opt) = _get_mimic_joint_info(
            fk_params)
        # Precompute vectorized-expansion indices. URDF disallows
        # mimic-of-mimic, which matches the assumption that every mimic
        # joint's parent is a non-mimic joint; verify and surface a clear
        # error otherwise so downstream gather/scatter remains safe.
        m_parent_int = np.asarray(m_parent, dtype=np.int64)
        mimic_mask = m_parent_int >= 0
        mimic_child_idx = np.where(mimic_mask)[0]
        if mimic_child_idx.size > 0:
            parent_of_mimic = m_parent_int[mimic_child_idx]
            if np.any(mimic_mask[parent_of_mimic]):
                bad = mimic_child_idx[mimic_mask[parent_of_mimic]]
                raise ValueError(
                    "Multi-EE batch IK does not support mimic-of-mimic "
                    "chains (task {}, child indices {}).".format(
                        t, bad.tolist()))
            mimic_mult_for_children = np.asarray(m_mult)[mimic_child_idx]
            mimic_off_for_children = np.asarray(m_off)[mimic_child_idx]
        else:
            parent_of_mimic = np.empty(0, dtype=np.int64)
            mimic_mult_for_children = np.empty(0, dtype=np.float64)
            mimic_off_for_children = np.empty(0, dtype=np.float64)
        task_info.append({
            'fk_params': fk_params,
            'mimic_parent_indices': m_parent,
            'mimic_multipliers': m_mult,
            'mimic_offsets': m_off,
            'non_mimic_indices': non_mimic,
            'n_opt': n_opt,
            'n_joints': fk_params['n_joints'],
            'union_mapping': task_mappings[t],
            'mimic_child_idx': mimic_child_idx,
            'mimic_parent_idx_flat': parent_of_mimic,
            'mimic_mult_flat': mimic_mult_for_children,
            'mimic_off_flat': mimic_off_for_children,
        })

    def _expand_task_full_angles(task_opt_angles, info):
        """Expand task's opt angles to full angles for that task's link_list.

        Mimic joints are resolved in one vectorized pass; their parents are
        guaranteed non-mimic by the solver-setup check above, so reading
        parent slots after the non-mimic fill is safe.
        """
        batch_size = task_opt_angles.shape[0]
        n_joints = info['n_joints']
        full_angles = np.zeros((batch_size, n_joints))
        full_angles[:, info['non_mimic_indices']] = task_opt_angles
        child_idx = info['mimic_child_idx']
        if child_idx.size > 0:
            parent_vals = full_angles[:, info['mimic_parent_idx_flat']]
            full_angles[:, child_idx] = (
                parent_vals * info['mimic_mult_flat']
                + info['mimic_off_flat'])
        return full_angles

    def _compute_task_jacobian_local(union_opt_angles, info):
        """Compute (J_opt_task, pos, rot) in the task's local opt space.

        Unlike an earlier version, this does not allocate a per-task union
        scatter buffer; callers are expected to write the returned
        task-local Jacobian directly into a preallocated stacked buffer
        using ``info['union_mapping']`` for the column indices.
        """
        mapping = info['union_mapping']
        task_opt = union_opt_angles[:, mapping]
        task_full = _expand_task_full_angles(task_opt, info)
        J_opt, pos, rot = compute_geometric_jacobian_batched_numpy(
            task_full, info['fk_params'],
            non_mimic_indices=info['non_mimic_indices'],
            mimic_parent_indices=info['mimic_parent_indices'],
            mimic_multipliers=info['mimic_multipliers'])
        return J_opt, pos, rot

    def solve(target_positions_list, target_rotations_list,
              initial_angles=None,
              max_iterations=30,
              damping=0.01,
              pos_threshold=0.001,
              rot_threshold=0.1,
              position_masks=True,
              rotation_masks=True,
              rotation_mirrors=None,
              task_weights=None,
              joint_weights=None,
              attempts_per_pose=1,
              use_current_angles=True,
              select_closest_to_initial=False,
              return_all_attempts=False,
              **kwargs):
        """Solve multi-EE batch IK.

        Parameters
        ----------
        target_positions_list : list of array-like
            ``target_positions_list[t]`` has shape ``(N, 3)`` for task t.
        target_rotations_list : list of array-like
            ``target_rotations_list[t]`` has shape ``(N, 3, 3)``.
        initial_angles : np.ndarray, optional
            Either ``(n_targets, union_n_opt)`` or ``(union_n_opt,)``. If
            None, random within union joint limits.
        max_iterations : int
        damping : float
        pos_threshold, rot_threshold : float
            Per-task thresholds used for success determination. A solve is
            successful when **all** tasks meet their thresholds.
        position_masks, rotation_masks : bool | str | list | per-task list
            If a single mask, applied to all tasks. If list with length
            n_tasks, per-task masks.
        rotation_mirrors : None | str | list
        task_weights : None | array-like of length n_tasks
            Per-task weights. Default uniform 1.0.
        attempts_per_pose, use_current_angles, select_closest_to_initial :
            As in single-EE solvers.
        return_all_attempts : bool
            If True, append a fourth return value: a dict with the result
            of *every* attempt, keyed ``'solutions'``
            ``(n_targets, attempts_per_pose, n_cols)``, ``'success'`` and
            ``'errors'`` ``(n_targets, attempts_per_pose)``. The first three
            return values are unchanged.

        Returns
        -------
        solutions : np.ndarray
            Shape ``(n_targets, union_n_opt)``. Maps back to the robot's full
            angle vector via ``union_joint_refs``.
        success : np.ndarray of bool
            Shape ``(n_targets,)``.
        errors : np.ndarray
            Shape ``(n_targets,)`` - weighted combined error across tasks.
        """
        # Normalize inputs to arrays.
        target_pos_arrays = [
            np.asarray(tp, dtype=np.float64) for tp in target_positions_list]
        target_rot_arrays = [
            np.asarray(tr, dtype=np.float64) for tr in target_rotations_list]
        if len(target_pos_arrays) != n_tasks:
            raise ValueError(
                "target_positions_list length {} does not match n_tasks={}"
                .format(len(target_pos_arrays), n_tasks))
        n_targets = target_pos_arrays[0].shape[0]
        for t in range(n_tasks):
            if target_pos_arrays[t].shape != (n_targets, 3):
                raise ValueError(
                    "target_positions_list[{}] must be shape (N, 3), got {}"
                    .format(t, target_pos_arrays[t].shape))
            if target_rot_arrays[t].shape != (n_targets, 3, 3):
                raise ValueError(
                    "target_rotations_list[{}] must be shape (N, 3, 3), got {}"
                    .format(t, target_rot_arrays[t].shape))

        # Per-task masks. Treat as per-task when ``val`` is a list of length
        # n_tasks AND is not interpretable as a single 3-axis mask. A flat
        # list of 3 scalar bools/ints when n_tasks == 3 is ambiguous; we
        # favor the single-mask interpretation for back-compat and require
        # callers to wrap per-task masks in a nested list in that case.
        _scalar_types = (
            bool, int, float, np.integer, np.floating, np.bool_)

        def _to_per_task(val, default):
            if val is None:
                return [default] * n_tasks
            if isinstance(val, list) and len(val) == n_tasks:
                if n_tasks == 3 and all(
                        isinstance(v, _scalar_types) for v in val):
                    # Looks like a single 3-axis mask; broadcast to tasks.
                    return [val] * n_tasks
                return list(val)
            return [val] * n_tasks
        pos_masks_per_task = _to_per_task(position_masks, True)
        rot_masks_per_task = _to_per_task(rotation_masks, True)
        if rotation_mirrors is None:
            rot_mirrors_per_task = [None] * n_tasks
        elif (isinstance(rotation_mirrors, list)
              and len(rotation_mirrors) == n_tasks):
            rot_mirrors_per_task = list(rotation_mirrors)
        else:
            rot_mirrors_per_task = [rotation_mirrors] * n_tasks

        pos_mask_arrs = [normalize_axis_mask(m) for m in pos_masks_per_task]
        rot_mask_arrs = [normalize_axis_mask(m) for m in rot_masks_per_task]
        mirror_rots = [
            _create_mirror_rotation_matrix(m) for m in rot_mirrors_per_task]

        # Task weights
        if task_weights is None:
            weights = np.ones(n_tasks, dtype=np.float64)
        else:
            weights = np.asarray(task_weights, dtype=np.float64)
            if weights.shape != (n_tasks,):
                raise ValueError(
                    "task_weights must have shape ({},), got {}"
                    .format(n_tasks, weights.shape))
            if np.any(weights < 0):
                raise ValueError("task_weights must be non-negative")
        sqrt_weights = np.sqrt(weights)

        # Per-task active rows
        active_rows_per_task = []
        for t in range(n_tasks):
            rows = []
            pm = pos_mask_arrs[t]
            rm = rot_mask_arrs[t]
            if np.sum(pm) > 0:
                for i in range(3):
                    if pm[i] > 0:
                        rows.append(i)
            if np.sum(rm) > 0:
                rows.extend([3, 4, 5])
            active_rows_per_task.append(np.array(rows, dtype=np.int32))

        # A task contributes to the DLS update only when it has both active
        # rows and a non-zero weight. Zero-weight tasks are retained for
        # success bookkeeping but skipped during optimization.
        contributes = np.array(
            [len(active_rows_per_task[t]) > 0 and weights[t] > 0
             for t in range(n_tasks)], dtype=bool)
        total_active = int(sum(
            len(active_rows_per_task[t])
            for t in range(n_tasks) if contributes[t]))
        if total_active == 0:
            raise ValueError(
                "Multi-EE batch IK has no active, non-zero-weight tasks "
                "to solve: every task is either fully masked out or has "
                "task_weight == 0.")

        # Precompute the DLS stack layout once: for each contributing task,
        # record its contiguous row slice in the stacked Jacobian.
        contrib_tasks = [t for t in range(n_tasks) if contributes[t]]
        row_ranges = {}
        cursor = 0
        for t in contrib_tasks:
            nrows = len(active_rows_per_task[t])
            row_ranges[t] = (cursor, cursor + nrows)
            cursor += nrows

        # Per-opt-variable weights for weighted DLS; None skips the fast-
        # path allocation and uses the plain unweighted update.
        if joint_weights is None:
            weight_diag = None
        else:
            weight_diag = np.asarray(joint_weights, dtype=np.float64)
            if weight_diag.shape != (union_n_opt,):
                raise ValueError(
                    "joint_weights must have shape ({},), got {}".format(
                        union_n_opt, weight_diag.shape))
            if np.any(weight_diag <= 0):
                raise ValueError("joint_weights must be strictly positive")
            if np.allclose(weight_diag, 1.0):
                weight_diag = None

        damping_eye = damping * np.eye(total_active)

        # Handle attempts_per_pose
        if attempts_per_pose > 1:
            target_pos_expanded = [
                np.repeat(tp, attempts_per_pose, axis=0)
                for tp in target_pos_arrays]
            target_rot_expanded = [
                np.repeat(tr, attempts_per_pose, axis=0)
                for tr in target_rot_arrays]
            n_expanded = n_targets * attempts_per_pose
            if initial_angles is not None and use_current_angles:
                init_angles = np.asarray(initial_angles)
                if init_angles.ndim == 1:
                    init_angles = np.tile(init_angles, (n_targets, 1))
                init_opt = np.zeros((n_expanded, union_n_opt))
                for it in range(n_targets):
                    init_opt[it * attempts_per_pose] = init_angles[it]
                    for a in range(1, attempts_per_pose):
                        idx = it * attempts_per_pose + a
                        init_opt[idx] = np.random.uniform(
                            joint_limits_lower, joint_limits_upper)
            else:
                init_opt = np.random.uniform(
                    joint_limits_lower, joint_limits_upper,
                    (n_expanded, union_n_opt))
        else:
            target_pos_expanded = target_pos_arrays
            target_rot_expanded = target_rot_arrays
            n_expanded = n_targets
            if initial_angles is not None:
                init_angles = np.asarray(initial_angles)
                if init_angles.ndim == 1:
                    init_angles = np.tile(init_angles, (n_targets, 1))
                if init_angles.shape != (n_targets, union_n_opt):
                    raise ValueError(
                        "initial_angles must have shape ({}, {}), got {}"
                        .format(n_targets, union_n_opt, init_angles.shape))
                init_opt = init_angles.copy()
            else:
                init_opt = np.random.uniform(
                    joint_limits_lower, joint_limits_upper,
                    (n_expanded, union_n_opt))

        opt_angles = init_opt.copy()

        def _compute_task_err(rot, pos, target_pos, target_rot, pos_mask,
                              rot_mask, mirror_rot):
            """Compute 6D error (batch, 6) for one task at world frame."""
            pos_err = (target_pos - pos) * pos_mask
            has_rot = np.sum(rot_mask) > 0
            if has_rot:
                rot_T = np.transpose(rot, axes=(0, 2, 1))
                r_diff = np.matmul(rot_T, target_rot)
                rot_err_local = 0.5 * np.stack([
                    r_diff[:, 2, 1] - r_diff[:, 1, 2],
                    r_diff[:, 0, 2] - r_diff[:, 2, 0],
                    r_diff[:, 1, 0] - r_diff[:, 0, 1]
                ], axis=1)
                if mirror_rot is not None:
                    target_rot_m = target_rot @ mirror_rot
                    r_diff_m = np.matmul(rot_T, target_rot_m)
                    rot_err_local_m = 0.5 * np.stack([
                        r_diff_m[:, 2, 1] - r_diff_m[:, 1, 2],
                        r_diff_m[:, 0, 2] - r_diff_m[:, 2, 0],
                        r_diff_m[:, 1, 0] - r_diff_m[:, 0, 1]
                    ], axis=1)
                    frob_direct = np.sum((target_rot - rot) ** 2, axis=(1, 2))
                    frob_mirror = np.sum(
                        (target_rot_m - rot) ** 2, axis=(1, 2))
                    use_mirror = (frob_mirror < 0.8 * frob_direct)[:, None]
                    rot_err_local = np.where(
                        use_mirror, rot_err_local_m, rot_err_local)
                rot_err_local *= rot_mask
                rot_err_world = np.einsum('bij,bj->bi', rot, rot_err_local)
            else:
                rot_err_world = np.zeros_like(pos_err)
            return np.concatenate([pos_err, rot_err_world], axis=1)

        # Preallocate the stacked Jacobian and residual buffers. Column
        # positions not in any contributing task's mapping stay zero for the
        # life of the solve; per task, each iteration only overwrites its
        # own (row-slice, mapped-column) cells.
        J_stack = np.zeros((n_expanded, total_active, union_n_opt))
        err_stack = np.zeros((n_expanded, total_active))

        # Main DLS iteration
        for _iter in range(max_iterations):
            for t in contrib_tasks:
                info = task_info[t]
                mapping = info['union_mapping']
                J_opt_t, pos_t, rot_t = _compute_task_jacobian_local(
                    opt_angles, info)
                full_err_t = _compute_task_err(
                    rot_t, pos_t,
                    target_pos_expanded[t], target_rot_expanded[t],
                    pos_mask_arrs[t], rot_mask_arrs[t], mirror_rots[t])
                rows_t = active_rows_per_task[t]
                rs, re_ = row_ranges[t]
                w = sqrt_weights[t]
                # Scatter task-local Jacobian into this task's row slice at
                # its union column positions; weights are folded in here.
                J_stack[:, rs:re_, mapping] = w * J_opt_t[:, rows_t, :]
                err_stack[:, rs:re_] = w * full_err_t[:, rows_t]

            if weight_diag is None:
                JJT = np.matmul(
                    J_stack, np.transpose(J_stack, (0, 2, 1))) + damping_eye
                solved = np.linalg.solve(
                    JJT, err_stack[..., np.newaxis]).squeeze(-1)
                delta_q = np.einsum('bji,bj->bi', J_stack, solved)
            else:
                # Weighted DLS: Δq = W J^T (J W J^T + λI)^{-1} e. JW
                # column-scales J_stack by weight_diag; J^T @ y then
                # equals (JW)^T @ y applied via einsum below.
                JW = J_stack * weight_diag
                JWJT = np.matmul(
                    JW, np.transpose(J_stack, (0, 2, 1))) + damping_eye
                solved = np.linalg.solve(
                    JWJT, err_stack[..., np.newaxis]).squeeze(-1)
                delta_q = np.einsum('bji,bj->bi', JW, solved)

            opt_angles = opt_angles + delta_q
            opt_angles = np.clip(
                opt_angles, joint_limits_lower, joint_limits_upper)

        # Final error evaluation per task (unweighted) for success determination
        pos_errs = np.zeros((n_expanded, n_tasks))
        rot_errs = np.zeros((n_expanded, n_tasks))
        combined_weighted = np.zeros(n_expanded)
        per_task_success = np.ones((n_expanded, n_tasks), dtype=bool)
        for t in range(n_tasks):
            info = task_info[t]
            mapping = info['union_mapping']
            task_opt = opt_angles[:, mapping]
            task_full = _expand_task_full_angles(task_opt, info)
            pos_f, rot_f = forward_kinematics_ee_batched_numpy(
                task_full, info['fk_params'])
            pm = pos_mask_arrs[t]
            rm = rot_mask_arrs[t]
            mirror_rot = mirror_rots[t]
            has_pos = np.sum(pm) > 0
            has_rot = np.sum(rm) > 0
            if has_pos:
                pe = np.sqrt(np.sum(
                    ((target_pos_expanded[t] - pos_f) * pm) ** 2, axis=1))
            else:
                pe = np.zeros(n_expanded)
            if has_rot:
                rot_T = np.transpose(rot_f, axes=(0, 2, 1))
                r_diff = np.matmul(rot_T, target_rot_expanded[t])
                rel = 0.5 * np.stack([
                    r_diff[:, 2, 1] - r_diff[:, 1, 2],
                    r_diff[:, 0, 2] - r_diff[:, 2, 0],
                    r_diff[:, 1, 0] - r_diff[:, 0, 1]
                ], axis=1) * rm
                re = np.sqrt(np.sum(rel ** 2, axis=1))
                if mirror_rot is not None:
                    target_rot_m = target_rot_expanded[t] @ mirror_rot
                    r_diff_m = np.matmul(rot_T, target_rot_m)
                    rel_m = 0.5 * np.stack([
                        r_diff_m[:, 2, 1] - r_diff_m[:, 1, 2],
                        r_diff_m[:, 0, 2] - r_diff_m[:, 2, 0],
                        r_diff_m[:, 1, 0] - r_diff_m[:, 0, 1]
                    ], axis=1) * rm
                    re_m = np.sqrt(np.sum(rel_m ** 2, axis=1))
                    re = np.minimum(re, re_m)
            else:
                re = np.zeros(n_expanded)
            pos_errs[:, t] = pe
            rot_errs[:, t] = re
            combined_weighted += weights[t] * (pe + re)
            if weights[t] == 0:
                # Zero-weighted tasks do not participate in optimization and
                # should not gate success either.
                continue
            if has_pos and has_rot:
                per_task_success[:, t] = (
                    (pe < pos_threshold) & (re < rot_threshold))
            elif has_pos:
                per_task_success[:, t] = pe < pos_threshold
            elif has_rot:
                per_task_success[:, t] = re < rot_threshold
            # else: stays True

        success = np.all(per_task_success, axis=1)

        # Attempts-per-pose selection
        if attempts_per_pose > 1:
            opt_rs = opt_angles.reshape(n_targets, attempts_per_pose, union_n_opt)
            success_rs = success.reshape(n_targets, attempts_per_pose)
            err_rs = combined_weighted.reshape(n_targets, attempts_per_pose)
            best_idx = np.zeros(n_targets, dtype=np.int32)
            for i in range(n_targets):
                if np.any(success_rs[i]):
                    cands = np.where(success_rs[i])[0]
                    best_idx[i] = cands[np.argmin(err_rs[i, cands])]
                else:
                    best_idx[i] = np.argmin(err_rs[i])
            solutions_out = opt_rs[np.arange(n_targets), best_idx]
            success_out = success_rs[np.arange(n_targets), best_idx]
            errors_out = err_rs[np.arange(n_targets), best_idx]
            if return_all_attempts:
                return (solutions_out, success_out, errors_out,
                        _group_attempts(opt_angles, success, combined_weighted,
                                        n_targets, attempts_per_pose))
            return solutions_out, success_out, errors_out

        if return_all_attempts:
            return (opt_angles, success, combined_weighted,
                    _group_attempts(opt_angles, success, combined_weighted,
                                    n_targets, attempts_per_pose))
        return opt_angles, success, combined_weighted

    solve.union_n_opt = union_n_opt
    solve.joint_limits_lower = joint_limits_lower
    solve.joint_limits_upper = joint_limits_upper
    solve.fk_params_list = fk_params_list
    solve.union_info = union_info
    solve.n_tasks = n_tasks
    solve.backend_name = 'numpy'
    solve.multi_ee = True

    return solve


def _create_jax_multi_ee_solver(fk_params_list, union_info):
    """Create a JAX multi-end-effector batch IK solver.

    Structural twin of :func:`_create_numpy_multi_ee_solver` that performs
    the per-iteration damped least-squares update under JIT compilation
    with ``jax.lax.fori_loop``. Task count, per-task kinematic chains, and
    per-task masks are static at trace time, so the per-task work unrolls
    into the JIT graph the same way the single-EE JAX solver unrolls its
    per-joint loops.

    Parameters
    ----------
    fk_params_list : list of dict
        One FK parameter dict per task (from :func:`extract_fk_parameters`).
    union_info : dict
        Output of :func:`_build_union_joint_mapping`.

    Returns
    -------
    callable
        ``solve(target_positions_list, target_rotations_list, ...)`` with
        the same signature and return shapes as the NumPy multi-EE solver.
    """
    import jax
    from jax import lax
    import jax.numpy as jnp

    n_tasks = len(fk_params_list)
    task_mappings = union_info['task_mappings']
    union_n_opt = union_info['union_n_opt']
    joint_limits_lower = jnp.array(union_info['union_joint_limits_lower'])
    joint_limits_upper = jnp.array(union_info['union_joint_limits_upper'])
    # Per-joint max velocities for the move_joints velocity-limit
    # gain scaling.  ``np.inf`` for joints with no advertised limit
    # (which makes the gain == 1 for those joints — no effect).
    joint_max_velocities = jnp.array(
        union_info.get('union_max_velocities',
                       np.full(union_n_opt, np.inf, dtype=np.float64)))

    # Per-task precomputed structural constants. Everything below depends
    # only on the kinematic chain (link_list, move_target) and is safe to
    # capture in JIT closures.
    task_static = []
    for t, fk_params in enumerate(fk_params_list):
        n_joints = fk_params['n_joints']
        (m_parent, m_mult, m_off, non_mimic, n_opt) = _get_mimic_joint_info(
            fk_params)
        # Precompute vectorized mimic expansion indices; disallow
        # mimic-of-mimic chains (URDF does not permit them).
        m_parent_int = np.asarray(m_parent, dtype=np.int64)
        mimic_mask = m_parent_int >= 0
        mimic_child_idx = np.where(mimic_mask)[0]
        if mimic_child_idx.size > 0:
            parent_of_mimic = m_parent_int[mimic_child_idx]
            if np.any(mimic_mask[parent_of_mimic]):
                bad = mimic_child_idx[mimic_mask[parent_of_mimic]]
                raise ValueError(
                    "Multi-EE batch IK (JAX) does not support mimic-of-"
                    "mimic chains (task {}, child indices {}).".format(
                        t, bad.tolist()))

        # JAX arrays of per-joint FK constants
        translations = [jnp.array(fk_params['link_translations'][i])
                        for i in range(n_joints)]
        local_rotations = [jnp.array(fk_params['link_rotations'][i])
                           for i in range(n_joints)]
        axes = [jnp.array(fk_params['joint_axes'][i])
                for i in range(n_joints)]
        base_pos = jnp.array(fk_params['base_position'])
        base_rot = jnp.array(fk_params['base_rotation'])
        ref_angles = fk_params['ref_angles']
        joint_types = fk_params['joint_types']
        ee_offset_pos = jnp.array(fk_params['ee_offset_position'])
        ee_offset_rot = jnp.array(fk_params['ee_offset_rotation'])

        # Precompute Rodrigues rotation-axis basis matrices per joint
        joint_K = []
        joint_K2 = []
        for i in range(n_joints):
            axis = np.array(fk_params['joint_axes'][i])
            axis_norm = axis / (np.linalg.norm(axis) + 1e-10)
            K = skew_symmetric_matrix(axis_norm)
            joint_K.append(jnp.array(K))
            joint_K2.append(jnp.array(K @ K))

        # Static Python copies for trace-time conditionals
        mimic_parents_py = [int(m_parent[i]) for i in range(n_joints)]
        mimic_mults_py = [float(m_mult[i]) for i in range(n_joints)]
        mimic_offs_py = [float(m_off[i]) for i in range(n_joints)]
        full_to_opt = {}
        for opt_idx, full_idx in enumerate(non_mimic):
            full_to_opt[int(full_idx)] = opt_idx

        non_mimic_jax = jnp.array(non_mimic.astype(np.int32))
        mapping_jax = jnp.array(task_mappings[t].astype(np.int32))

        task_static.append({
            'n_joints': n_joints,
            'n_opt': n_opt,
            'translations': translations,
            'local_rotations': local_rotations,
            'axes': axes,
            'base_pos': base_pos,
            'base_rot': base_rot,
            'ref_angles': ref_angles,
            'joint_types': joint_types,
            'ee_offset_pos': ee_offset_pos,
            'ee_offset_rot': ee_offset_rot,
            'joint_K': joint_K,
            'joint_K2': joint_K2,
            'mimic_parents_py': mimic_parents_py,
            'mimic_mults_py': mimic_mults_py,
            'mimic_offs_py': mimic_offs_py,
            'full_to_opt': full_to_opt,
            'non_mimic_jax': non_mimic_jax,
            'mapping_jax': mapping_jax,
        })

    _jit_cache = {}

    def _create_solver_fn(max_iterations, damping, pos_threshold,
                          rot_threshold, pos_mask_arrs, rot_mask_arrs,
                          rotation_mirrors, task_weights_tuple,
                          weight_diag_tuple=None,
                          joint_limit_avoidance=0.0):
        """Create a JIT-compiled multi-EE solver for a given configuration.

        ``weight_diag_tuple`` is either None or a tuple of floats of length
        ``union_n_opt`` specifying per-opt-variable weights for a weighted
        DLS ``Δq = W J^T (J W J^T + λI)^-1 e``.

        ``joint_limit_avoidance`` (>0) activates Yoshikawa-style
        joint-limit weighting + null-space avoidance.  When set,
        ``weight_diag_tuple`` is ignored — the joint-limit weight is
        recomputed every iteration.
        """
        # Per-task mask arrays as JAX (static at graph build)
        pos_masks = [jnp.array(m) for m in pos_mask_arrs]
        rot_masks = [jnp.array(m) for m in rot_mask_arrs]

        # Per-task mirror rotations (may be None)
        mirror_rots = []
        for m in rotation_mirrors:
            mr_np = _create_mirror_rotation_matrix(m)
            mirror_rots.append(jnp.array(mr_np) if mr_np is not None else None)

        # Derive per-task active Jacobian rows (static at graph build)
        active_rows_per_task = []
        has_pos_per_task = []
        has_rot_per_task = []
        for t in range(n_tasks):
            pm = pos_mask_arrs[t]
            rm = rot_mask_arrs[t]
            has_pos = float(np.sum(pm)) > 0
            has_rot = float(np.sum(rm)) > 0
            rows = []
            if has_pos:
                for i in range(3):
                    if pm[i] > 0:
                        rows.append(i)
            if has_rot:
                rows.extend([3, 4, 5])
            active_rows_per_task.append(rows)
            has_pos_per_task.append(has_pos)
            has_rot_per_task.append(has_rot)

        weights = np.asarray(task_weights_tuple, dtype=np.float64)
        sqrt_weights = [float(np.sqrt(w)) for w in weights]

        # A task contributes only if it has both active rows and weight > 0.
        contrib_tasks = [
            t for t in range(n_tasks)
            if len(active_rows_per_task[t]) > 0 and weights[t] > 0]
        total_active = sum(
            len(active_rows_per_task[t]) for t in contrib_tasks)
        if total_active == 0:
            raise ValueError(
                "Multi-EE batch IK (JAX) has no active, non-zero-weight "
                "tasks to solve: every task is either fully masked out or "
                "has task_weight == 0.")

        # Per-contributing-task row slice in the stacked system
        row_ranges = {}
        cursor = 0
        for t in contrib_tasks:
            nrows = len(active_rows_per_task[t])
            row_ranges[t] = (cursor, cursor + nrows)
            cursor += nrows

        active_rows_jax = {
            t: jnp.array(active_rows_per_task[t], dtype=jnp.int32)
            for t in contrib_tasks
        }

        damping_eye = damping * jnp.eye(total_active)

        if weight_diag_tuple is None:
            weight_diag_jax = None
        else:
            weight_diag_jax = jnp.array(
                np.asarray(weight_diag_tuple, dtype=np.float64))

        def _compute_task_jac_local(opt_angles_batch, ts):
            """Task-local Jacobian + pose from union opt angles."""
            batch_size = opt_angles_batch.shape[0]
            n_joints = ts['n_joints']
            n_opt = ts['n_opt']

            # Expand union opt -> task full angles.
            task_opt = opt_angles_batch[:, ts['mapping_jax']]
            full_angles = jnp.zeros((batch_size, n_joints))
            full_angles = full_angles.at[:, ts['non_mimic_jax']].set(task_opt)
            for i in range(n_joints):
                if ts['mimic_parents_py'][i] >= 0:
                    full_angles = full_angles.at[:, i].set(
                        full_angles[:, ts['mimic_parents_py'][i]]
                        * ts['mimic_mults_py'][i]
                        + ts['mimic_offs_py'][i])

            current_pos = jnp.tile(ts['base_pos'], (batch_size, 1))
            current_rot = jnp.tile(ts['base_rot'], (batch_size, 1, 1))
            joint_positions = []
            joint_axes_world = []
            for i in range(n_joints):
                current_pos = current_pos + jnp.einsum(
                    'bij,j->bi', current_rot, ts['translations'][i])
                current_rot = jnp.einsum(
                    'bij,jk->bik', current_rot, ts['local_rotations'][i])
                joint_positions.append(current_pos)
                joint_axes_world.append(jnp.einsum(
                    'bij,j->bi', current_rot, ts['axes'][i]))
                delta = full_angles[:, i] - ts['ref_angles'][i]
                if ts['joint_types'][i] == 'prismatic':
                    current_pos = current_pos + jnp.einsum(
                        'bij,j,b->bi', current_rot, ts['axes'][i], delta)
                else:
                    c = jnp.cos(delta)[:, None, None]
                    s = jnp.sin(delta)[:, None, None]
                    joint_rots = (jnp.eye(3) + s * ts['joint_K'][i]
                                  + (1 - c) * ts['joint_K2'][i])
                    current_rot = jnp.einsum(
                        'bij,bjk->bik', current_rot, joint_rots)

            ee_pos = current_pos + jnp.einsum(
                'bij,j->bi', current_rot, ts['ee_offset_pos'])
            ee_rot = jnp.einsum(
                'bij,jk->bik', current_rot, ts['ee_offset_rot'])

            J_v = jnp.zeros((batch_size, 3, n_joints))
            J_w = jnp.zeros((batch_size, 3, n_joints))
            for i in range(n_joints):
                z_i = joint_axes_world[i]
                p_i = joint_positions[i]
                if ts['joint_types'][i] in ('revolute', 'continuous'):
                    jv = jnp.cross(z_i, ee_pos - p_i)
                    jw = z_i
                else:
                    jv = z_i
                    jw = jnp.zeros_like(z_i)
                J_v = J_v.at[:, :, i].set(jv)
                J_w = J_w.at[:, :, i].set(jw)
            J_full = jnp.concatenate([J_v, J_w], axis=1)

            # Fold mimic contributions into opt columns
            J_opt = jnp.zeros((batch_size, 6, n_opt))
            for i in range(n_joints):
                if ts['mimic_parents_py'][i] < 0:
                    opt_idx = ts['full_to_opt'][i]
                    J_opt = J_opt.at[:, :, opt_idx].add(J_full[:, :, i])
                else:
                    parent = ts['mimic_parents_py'][i]
                    if parent in ts['full_to_opt']:
                        opt_idx = ts['full_to_opt'][parent]
                        J_opt = J_opt.at[:, :, opt_idx].add(
                            ts['mimic_mults_py'][i] * J_full[:, :, i])
            return J_opt, ee_pos, ee_rot

        def _task_world_err(pos, rot, target_pos, target_rot,
                            pos_mask, rot_mask, mirror_rot, has_rot):
            """6D world-frame residual (batch, 6) for one task."""
            pos_err = (target_pos - pos) * pos_mask
            if has_rot:
                rot_err_local = rotation_error_so3_log_batch(rot, target_rot)
                if mirror_rot is not None:
                    target_rot_m = target_rot @ mirror_rot
                    rot_err_local_m = rotation_error_so3_log_batch(
                        rot, target_rot_m)
                    frob_direct = jnp.sum((target_rot - rot) ** 2, axis=(1, 2))
                    frob_mirror = jnp.sum(
                        (target_rot_m - rot) ** 2, axis=(1, 2))
                    use_mirror = (frob_mirror < 0.8 * frob_direct)[:, None]
                    rot_err_local = jnp.where(
                        use_mirror, rot_err_local_m, rot_err_local)
                rot_err_local_masked = rot_err_local * rot_mask
                rot_err_world = jnp.einsum(
                    'bij,bj->bi', rot, rot_err_local_masked)
            else:
                rot_err_world = jnp.zeros_like(pos_err)
            return jnp.concatenate([pos_err, rot_err_world], axis=1)

        # Skrobot move_joints velocity-limit gain scaling, mirrored
        # for batch:
        #   for each joint: gain_i = max_velocity_i / |Δq_i / Δt|,
        #                   capped at 1.0 (= no scaling)
        #   min_gain = min over joints (per batch row)
        #   Δq_scaled = min_gain · Δq
        # Joints with max_velocity == ∞ contribute gain = ∞ → capped
        # at 1.0 (no effect).  Without this scaling the unweighted
        # damped least-squares update overshoots on high-DoF cross-
        # body problems and oscillates by 10°+ at iter 1; the
        # uniform shrink keeps every joint within its velocity bound.
        PERIODIC_TIME = 0.5

        def _apply_velocity_gain(delta_q):
            eps = 1e-12
            vel_abs = jnp.abs(delta_q) / PERIODIC_TIME
            ratio = joint_max_velocities[None, :] / jnp.maximum(
                vel_abs, eps)
            gain_per = jnp.where(
                vel_abs > eps, ratio,
                jnp.full_like(vel_abs, jnp.inf))
            gain_per = jnp.minimum(gain_per, 1.0)
            min_gain = jnp.min(gain_per, axis=-1, keepdims=True)
            return delta_q * min_gain

        def solve_batched(init_opt_angles, target_positions_stack,
                          target_rotations_stack):
            """Run the DLS loop.

            target_positions_stack: (n_tasks, batch, 3)
            target_rotations_stack: (n_tasks, batch, 3, 3)
            """

            def body_fn(_, state):
                # state is (opt_angles, phi_prev).  phi_prev is only
                # consulted when joint_limit_avoidance > 0; otherwise
                # it's carried through as a placeholder.
                opt_angles = state[0] if isinstance(state, tuple) else state
                J_rows = []
                err_rows = []
                for t in contrib_tasks:
                    ts = task_static[t]
                    J_opt_t, pos_t, rot_t = _compute_task_jac_local(
                        opt_angles, ts)
                    target_pos_t = target_positions_stack[t]
                    target_rot_t = target_rotations_stack[t]
                    full_err_t = _task_world_err(
                        pos_t, rot_t, target_pos_t, target_rot_t,
                        pos_masks[t], rot_masks[t], mirror_rots[t],
                        has_rot_per_task[t])
                    rows_idx = active_rows_jax[t]
                    J_sel = J_opt_t[:, rows_idx, :]
                    e_sel = full_err_t[:, rows_idx]
                    w = sqrt_weights[t]
                    # Scatter task-local Jacobian columns into the union
                    # column positions.
                    batch = J_sel.shape[0]
                    n_rows = J_sel.shape[1]
                    J_slice_union = jnp.zeros((batch, n_rows, union_n_opt))
                    J_slice_union = J_slice_union.at[:, :, ts['mapping_jax']].set(
                        w * J_sel)
                    J_rows.append(J_slice_union)
                    err_rows.append(w * e_sel)

                J_stack = jnp.concatenate(J_rows, axis=1)
                err_stack = jnp.concatenate(err_rows, axis=1)

                # Yoshikawa joint-limit-aware DLS + null-space
                # avoidance.  Lets the batch IK converge to the same
                # local minima as the iterative numpy IK path on
                # cross-body redundant problems (high-DoF humanoids).
                #
                # Per iteration:
                #   φ_i  = |dH/dt|  Yoshikawa joint-limit measure
                #          (∞ at the limit, 0 at the centre).
                #   W_ii = 1.0          if φ_i decreased vs prev iter
                #                       (joint moving away from limit)
                #        = 1/(1+φ_i)    if φ_i increased
                #                       (moving toward limit, restrict)
                #   k    = manipulability damping
                #          k = gain·(1−m/lim)²  if m < lim
                #          k = 0                otherwise
                #   J⁺   = W Jᵀ (J W Jᵀ + (k+λ²) I)⁻¹
                #   z    = α · W · ∇_q φ        (null-space, scaled by
                #                                 W so the singular
                #                                 1/v³ term is killed
                #                                 near limits)
                #   Δq   = J⁺ e + (I − J⁺J) z
                #
                # ``phi_prev`` is carried through ``lax.fori_loop`` so
                # the asymmetric weight rule (full mobility when
                # escaping a limit) can be evaluated each step.
                if joint_limit_avoidance > 0.0:
                    phi_prev = state[1]
                    # ``joint_angle_limit_weight`` clamps the joint
                    # angle to ``limit ∓ 1°`` BEFORE computing φ
                    # (see ``joint.py``).  Without this clamp, once
                    # a joint hits a limit ``v_jl → 0`` and ``φ → ∞``,
                    # which under the asymmetric weight rule pegs
                    # ``W → 0`` and the joint can never escape —
                    # high-DoF humanoid shoulders get stuck at ±π in
                    # cross-body solves for exactly this reason.  The
                    # 1° pad keeps φ bounded so W stays usable enough
                    # to drive the joint away from the limit on
                    # subsequent iterations.
                    one_deg = 0.017453292519943295
                    # For joints whose limits are ±∞ (virtual base),
                    # the clamp is a no-op and we mask φ to zero
                    # below (the limit-avoidance gradient is
                    # undefined when one bound is at infinity).
                    safe_lower = joint_limits_lower + one_deg
                    safe_upper = joint_limits_upper - one_deg
                    opt_for_phi = jnp.clip(
                        opt_angles, safe_lower, safe_upper)
                    v_jl = joint_limits_upper - opt_for_phi
                    w_jl = opt_for_phi - joint_limits_lower
                    u_jl = (2.0 * opt_for_phi
                            - joint_limits_upper - joint_limits_lower)
                    span2_jl = (
                        joint_limits_upper - joint_limits_lower) ** 2

                    # Yoshikawa φ.  With the 1° pad ``v_jl, w_jl ≥ 1°``
                    # so φ is finite (large but bounded).  Mask out
                    # joints with infinite limits (no contribution).
                    phi_curr = span2_jl * jnp.abs(u_jl) / (
                        4.0 * v_jl ** 2 * w_jl ** 2)
                    inf_limit = (jnp.isinf(joint_limits_lower)
                                 | jnp.isinf(joint_limits_upper))
                    phi_curr = jnp.where(inf_limit, 0.0, phi_curr)
                    phi_curr = jnp.clip(phi_curr, 0.0, 1e6)

                    # Asymmetric weight rule: shrink only when φ
                    # is increasing (joint moving toward the limit);
                    # restore full mobility otherwise.  Mirrors
                    # ``calc_weight_from_joint_limit``.
                    w_diag = jnp.where(
                        phi_curr >= phi_prev,
                        1.0 / (1.0 + joint_limit_avoidance * phi_curr),
                        1.0)

                    # Per-batch manipulability switch.  Skrobot picks
                    # k = 0 when m > 0.1 (returns ``np.linalg.pinv``)
                    # and k = gain·(1−m/lim)² when m < 0.1
                    # (returns DLS).  We replicate that by computing
                    # BOTH branches and selecting per batch with
                    # ``jnp.where`` — JAX vmap can't conditionally
                    # branch but the computation cost is dominated by
                    # the SVD inside ``jnp.linalg.pinv`` and the
                    # ``solve`` inside DLS, both of which fan out
                    # across the batch in parallel on the GPU.
                    JJT_raw = jnp.matmul(
                        J_stack, jnp.transpose(J_stack, (0, 2, 1)))
                    det_JJT = jnp.linalg.det(JJT_raw)
                    m = jnp.sqrt(jnp.clip(det_JJT, 0.0, None))
                    manip_lim = 0.1
                    manip_gain = 0.001

                    w_diag_b = w_diag[:, None, :]
                    JW = J_stack * w_diag_b

                    # DLS branch (low manipulability):
                    #   k = manip_gain·(1−m/lim)²   when m < lim
                    #     = 1e-6                    otherwise (floor)
                    #   Δq = W Jᵀ (J W Jᵀ + k I)⁻¹ e
                    # No additional ``damping_eye`` term here — an
                    # extra λ²I (=0.01 I) on top of the manip-adaptive
                    # k over-damps the step by ~5 orders of magnitude
                    # when ``m`` is high enough that k_dls→0, driving
                    # the solve into a different basin on cross-body
                    # high-DoF problems.  The 1e-6 floor keeps the
                    # solve numerically stable at the boundary.
                    k_dls = jnp.where(
                        m < manip_lim,
                        manip_gain * (1.0 - m / manip_lim) ** 2,
                        1e-6)
                    n_rows = J_stack.shape[1]
                    k_eye_dls = (k_dls[:, None, None]
                                 * jnp.eye(n_rows)[None, :, :])
                    A_dls = (jnp.matmul(
                                JW, jnp.transpose(J_stack, (0, 2, 1)))
                             + k_eye_dls)
                    Ainv_e_dls = jnp.linalg.solve(
                        A_dls,
                        err_stack[..., jnp.newaxis]).squeeze(-1)
                    delta_dls = jnp.einsum(
                        'bji,bj->bi', JW, Ainv_e_dls)

                    # Pinv branch (high manipulability, k=0):
                    # ``sr_inverse(J, k=0, weight=W)`` returns
                    # ``W J^T pinv(J W J^T)`` when W is non-uniform
                    # (and falls back to ``pinv(J)`` only if every
                    # element of W is identical).  The previous JAX
                    # form ``W * pinv(J)`` is equivalent ONLY for
                    # uniform W; for the joint-limit-weighted case
                    # the correct denominator is ``J W J^T``, not
                    # ``J J^T``, and the per-joint W reduction must
                    # propagate inside the inverse so a near-zero W_i
                    # actually masks that joint's contribution.
                    JWJT_pinv = jnp.matmul(
                        JW, jnp.transpose(J_stack, (0, 2, 1)))
                    JWJT_pinv_inv = jnp.linalg.pinv(JWJT_pinv)
                    Ae_pinv = jnp.einsum(
                        'bij,bj->bi', JWJT_pinv_inv, err_stack)
                    delta_pinv = jnp.einsum(
                        'bji,bj->bi', JW, Ae_pinv)

                    use_pinv = (m >= manip_lim)
                    delta_primary = jnp.where(
                        use_pinv[:, None], delta_pinv, delta_dls)

                    # Null-space joint-limit avoidance:
                    #   Δq = J# e + (I − J#J) y
                    # where y is the per-joint null-space gradient
                    # ``r·|r|`` with r = (center − q) / half_span ∈
                    # [−1, 1] (bounded; the unbounded ``dφ/dq`` form
                    # was numerically unstable in early iterations).
                    # ``avoid_nspace_gain = 0.01`` is the same gain
                    # used by ``calc_joint_angle_speed``.
                    avoid_nspace_gain = 0.01
                    half_span = (joint_limits_upper
                                 - joint_limits_lower) * 0.5
                    center = (joint_limits_upper
                              + joint_limits_lower) * 0.5
                    safe_half = jnp.where(
                        inf_limit, 1.0, jnp.maximum(half_span, one_deg))
                    r_norm = (center - opt_angles) / safe_half
                    r_norm = jnp.where(inf_limit, 0.0, r_norm)
                    nspace_y = avoid_nspace_gain * r_norm * jnp.abs(r_norm)

                    # (I − J#J) y in DLS form:
                    #   J#J y = JW.T (JWJT + kI)⁻¹ J y
                    # so null_dls = y − JW.T (JWJT + kI)⁻¹ J y
                    Jy = jnp.einsum('bij,bj->bi', J_stack, nspace_y)
                    Ainv_Jy_dls = jnp.linalg.solve(
                        A_dls, Jy[..., jnp.newaxis]).squeeze(-1)
                    JsJy_dls = jnp.einsum(
                        'bji,bj->bi', JW, Ainv_Jy_dls)
                    null_dls = nspace_y - JsJy_dls

                    # (I − J#J) y in pinv form:
                    #   J#J y = JW.T pinv(JWJT) J y
                    Ainv_Jy_pinv = jnp.einsum(
                        'bij,bj->bi', JWJT_pinv_inv, Jy)
                    JsJy_pinv = jnp.einsum(
                        'bji,bj->bi', JW, Ainv_Jy_pinv)
                    null_pinv = nspace_y - JsJy_pinv

                    null_term = jnp.where(
                        use_pinv[:, None], null_pinv, null_dls)
                    delta_q = delta_primary + null_term

                    # Velocity-limit gain scaling.  Identical Δq /
                    # step semantics so the DLS + null-space iterate
                    # matches the iterative numpy IK path bit-for-bit
                    # on per-joint magnitudes.
                    delta_q = _apply_velocity_gain(delta_q)

                    new_opt = jnp.clip(
                        opt_angles + delta_q,
                        joint_limits_lower, joint_limits_upper)
                    return (new_opt, phi_curr)
                elif weight_diag_jax is None:
                    # Adaptive damping by per-batch manipulability:
                    #   m  = √det(JJᵀ)
                    #   k  = 0                       if m ≥ 0.1
                    #      = gain · (1 − m/0.1)²     otherwise
                    #   Δq = Jᵀ (JJᵀ + k I)⁻¹ e
                    # No additional constant damping — adding it
                    # caused iter-1 sign flips on cross-body
                    # high-DoF problems vs the iterative numpy IK
                    # pseudo-inverse path.
                    JJT_raw = jnp.matmul(
                        J_stack, jnp.transpose(J_stack, (0, 2, 1)))
                    det_JJT = jnp.linalg.det(JJT_raw)
                    m = jnp.sqrt(jnp.clip(det_JJT, 0.0, None))
                    manip_lim = 0.1
                    manip_gain = 0.001
                    # Floor k at 1e-6 to keep solve numerically
                    # stable when m is right at the boundary; the
                    # bias is a thousandth of the maximum k so the
                    # iterate matches the iterative pseudo-inverse
                    # path to ~5 significant figures in practice.
                    k_adaptive = jnp.where(
                        m < manip_lim,
                        manip_gain * (1.0 - m / manip_lim) ** 2,
                        1e-6)
                    n_rows = J_stack.shape[1]
                    k_eye_b = (k_adaptive[:, None, None]
                               * jnp.eye(n_rows)[None, :, :])
                    JJT = JJT_raw + k_eye_b
                    solved = jnp.linalg.solve(
                        JJT, err_stack[..., jnp.newaxis]).squeeze(-1)
                    delta_q = jnp.einsum('bji,bj->bi', J_stack, solved)
                else:
                    JW = J_stack * weight_diag_jax
                    JWJT = jnp.matmul(
                        JW, jnp.transpose(J_stack, (0, 2, 1))) + damping_eye
                    solved = jnp.linalg.solve(
                        JWJT, err_stack[..., jnp.newaxis]).squeeze(-1)
                    delta_q = jnp.einsum('bji,bj->bi', JW, solved)
                # Same velocity-limit gain scaling as the joint-limit
                # branch.  Without this, the solve overshoots on
                # high-DoF cross-body problems (e.g. 36-joint
                # humanoid aiming) where the unscaled Δq exceeds
                # max_velocity * periodic_time on at least one joint
                # per iteration.
                delta_q = _apply_velocity_gain(delta_q)
                new_opt = opt_angles + delta_q
                new_opt = jnp.clip(
                    new_opt, joint_limits_lower, joint_limits_upper)
                if isinstance(state, tuple):
                    return (new_opt, state[1])
                return new_opt

            if joint_limit_avoidance > 0.0:
                # Skrobot inits ``previous_joint_angle_limit_weight``
                # at +∞, which makes the first iteration's asymmetric
                # rule fall through to ``φ_curr < φ_prev`` (i.e.
                # weight = 1.0) so every joint starts with full
                # mobility regardless of its initial distance from a
                # limit.  Without this initial state, joints that
                # begin near a limit (e.g. a bent-knee rest stance)
                # get clamped on iteration 1.
                init_phi = jnp.full_like(init_opt_angles, 1e9)
                final_state = lax.fori_loop(
                    0, max_iterations, body_fn,
                    (init_opt_angles, init_phi))
                final_opt = final_state[0]
            else:
                final_opt = lax.fori_loop(
                    0, max_iterations, body_fn, init_opt_angles)

            # Per-task final error for success/error reporting.
            batch = init_opt_angles.shape[0]
            combined_weighted = jnp.zeros(batch)
            per_task_success_stack = []
            for t in range(n_tasks):
                ts = task_static[t]
                _, pos_f, rot_f = _compute_task_jac_local(final_opt, ts)
                target_pos_t = target_positions_stack[t]
                target_rot_t = target_rotations_stack[t]
                has_pos = has_pos_per_task[t]
                has_rot = has_rot_per_task[t]
                if has_pos:
                    pe = jnp.sqrt(jnp.sum(
                        ((target_pos_t - pos_f) * pos_masks[t]) ** 2, axis=1))
                else:
                    pe = jnp.zeros(batch)
                if has_rot:
                    rel = rotation_error_so3_log_batch(rot_f, target_rot_t)
                    rel_masked = rel * rot_masks[t]
                    re = jnp.sqrt(jnp.sum(rel_masked ** 2, axis=1))
                    if mirror_rots[t] is not None:
                        target_rot_m = target_rot_t @ mirror_rots[t]
                        rel_m = rotation_error_so3_log_batch(
                            rot_f, target_rot_m)
                        re_m = jnp.sqrt(jnp.sum(
                            (rel_m * rot_masks[t]) ** 2, axis=1))
                        re = jnp.minimum(re, re_m)
                else:
                    re = jnp.zeros(batch)
                combined_weighted = combined_weighted + float(weights[t]) * (pe + re)
                if weights[t] == 0:
                    per_task_success_stack.append(
                        jnp.ones(batch, dtype=bool))
                    continue
                if has_pos and has_rot:
                    ok = (pe < pos_threshold) & (re < rot_threshold)
                elif has_pos:
                    ok = pe < pos_threshold
                elif has_rot:
                    ok = re < rot_threshold
                else:
                    ok = jnp.ones(batch, dtype=bool)
                per_task_success_stack.append(ok)

            success = jnp.all(
                jnp.stack(per_task_success_stack, axis=0), axis=0)
            return final_opt, success, combined_weighted

        return jax.jit(solve_batched)

    def solve(target_positions_list, target_rotations_list,
              initial_angles=None,
              max_iterations=30,
              damping=0.01,
              pos_threshold=0.001,
              rot_threshold=0.1,
              position_masks=True,
              rotation_masks=True,
              rotation_mirrors=None,
              task_weights=None,
              joint_weights=None,
              attempts_per_pose=1,
              use_current_angles=True,
              select_closest_to_initial=False,
              joint_limit_avoidance=0.0,
              return_all_attempts=False,
              **kwargs):
        """Solve multi-EE batch IK on JAX.

        Signature mirrors :func:`_create_numpy_multi_ee_solver`'s ``solve``.

        ``joint_limit_avoidance`` (default 0 = off) activates a
        Yoshikawa-style joint-limit-aware DLS + null-space gradient
        equivalent to the one used by
        :meth:`RobotModel.inverse_kinematics_loop`.  Useful for
        cross-body redundant problems (e.g. high-DoF humanoid aiming
        clips) where pure DLS gets stuck in a local minimum that
        random reseeding alone can't escape.
        """
        # Normalize inputs.
        target_pos_arrays = [
            np.asarray(tp, dtype=np.float64) for tp in target_positions_list]
        target_rot_arrays = [
            np.asarray(tr, dtype=np.float64) for tr in target_rotations_list]
        if len(target_pos_arrays) != n_tasks:
            raise ValueError(
                "target_positions_list length {} does not match n_tasks={}"
                .format(len(target_pos_arrays), n_tasks))
        n_targets = target_pos_arrays[0].shape[0]
        for t in range(n_tasks):
            if target_pos_arrays[t].shape != (n_targets, 3):
                raise ValueError(
                    "target_positions_list[{}] must be shape (N, 3), got {}"
                    .format(t, target_pos_arrays[t].shape))
            if target_rot_arrays[t].shape != (n_targets, 3, 3):
                raise ValueError(
                    "target_rotations_list[{}] must be shape (N, 3, 3), got {}"
                    .format(t, target_rot_arrays[t].shape))

        # Per-task masks / mirrors (same rule as NumPy path).
        _scalar_types = (
            bool, int, float, np.integer, np.floating, np.bool_)

        def _to_per_task(val, default):
            if val is None:
                return [default] * n_tasks
            if isinstance(val, list) and len(val) == n_tasks:
                if n_tasks == 3 and all(
                        isinstance(v, _scalar_types) for v in val):
                    return [val] * n_tasks
                return list(val)
            return [val] * n_tasks

        pos_masks_per_task = _to_per_task(position_masks, True)
        rot_masks_per_task = _to_per_task(rotation_masks, True)
        if rotation_mirrors is None:
            rot_mirrors_per_task = [None] * n_tasks
        elif (isinstance(rotation_mirrors, list)
              and len(rotation_mirrors) == n_tasks):
            rot_mirrors_per_task = list(rotation_mirrors)
        else:
            rot_mirrors_per_task = [rotation_mirrors] * n_tasks

        pos_mask_arrs = [normalize_axis_mask(m) for m in pos_masks_per_task]
        rot_mask_arrs = [normalize_axis_mask(m) for m in rot_masks_per_task]

        if task_weights is None:
            weights = np.ones(n_tasks, dtype=np.float64)
        else:
            weights = np.asarray(task_weights, dtype=np.float64)
            if weights.shape != (n_tasks,):
                raise ValueError(
                    "task_weights must have shape ({},), got {}"
                    .format(n_tasks, weights.shape))
            if np.any(weights < 0):
                raise ValueError("task_weights must be non-negative")

        # Resolve initial angles in union opt space.
        lower_np = np.asarray(union_info['union_joint_limits_lower'])
        upper_np = np.asarray(union_info['union_joint_limits_upper'])

        if attempts_per_pose > 1:
            target_pos_expanded = [
                np.repeat(tp, attempts_per_pose, axis=0)
                for tp in target_pos_arrays]
            target_rot_expanded = [
                np.repeat(tr, attempts_per_pose, axis=0)
                for tr in target_rot_arrays]
            n_expanded = n_targets * attempts_per_pose
            if initial_angles is not None and use_current_angles:
                init_angles = np.asarray(initial_angles)
                if init_angles.ndim == 1:
                    init_angles = np.tile(init_angles, (n_targets, 1))
                init_opt = np.zeros((n_expanded, union_n_opt))
                for it in range(n_targets):
                    init_opt[it * attempts_per_pose] = init_angles[it]
                    for a in range(1, attempts_per_pose):
                        idx = it * attempts_per_pose + a
                        init_opt[idx] = np.random.uniform(lower_np, upper_np)
            else:
                init_opt = np.random.uniform(
                    lower_np, upper_np, (n_expanded, union_n_opt))
        else:
            target_pos_expanded = target_pos_arrays
            target_rot_expanded = target_rot_arrays
            n_expanded = n_targets
            if initial_angles is not None:
                init_angles = np.asarray(initial_angles)
                if init_angles.ndim == 1:
                    init_angles = np.tile(init_angles, (n_targets, 1))
                if init_angles.shape != (n_targets, union_n_opt):
                    raise ValueError(
                        "initial_angles must have shape ({}, {}), got {}"
                        .format(n_targets, union_n_opt, init_angles.shape))
                init_opt = init_angles.copy()
            else:
                init_opt = np.random.uniform(
                    lower_np, upper_np, (n_expanded, union_n_opt))

        # Stack targets for JAX: (n_tasks, batch, 3) and (n_tasks, batch, 3, 3)
        target_pos_stack = jnp.stack(
            [jnp.array(p.astype(np.float64)) for p in target_pos_expanded],
            axis=0)
        target_rot_stack = jnp.stack(
            [jnp.array(r.astype(np.float64)) for r in target_rot_expanded],
            axis=0)
        init_opt_jax = jnp.array(init_opt.astype(np.float64))

        if joint_weights is None:
            weight_diag_tuple = None
        else:
            weight_diag_arr = np.asarray(joint_weights, dtype=np.float64)
            if weight_diag_arr.shape != (union_n_opt,):
                raise ValueError(
                    "joint_weights must have shape ({},), got {}".format(
                        union_n_opt, weight_diag_arr.shape))
            if np.any(weight_diag_arr <= 0):
                raise ValueError("joint_weights must be strictly positive")
            if np.allclose(weight_diag_arr, 1.0):
                weight_diag_tuple = None
            else:
                weight_diag_tuple = tuple(float(w) for w in weight_diag_arr)

        cache_key = (
            max_iterations, damping, pos_threshold, rot_threshold,
            tuple(tuple(pm) for pm in pos_mask_arrs),
            tuple(tuple(rm) for rm in rot_mask_arrs),
            tuple(rot_mirrors_per_task),
            tuple(float(w) for w in weights),
            weight_diag_tuple,
            float(joint_limit_avoidance),
        )
        if cache_key not in _jit_cache:
            _jit_cache[cache_key] = _create_solver_fn(
                max_iterations, damping, pos_threshold, rot_threshold,
                pos_mask_arrs, rot_mask_arrs, rot_mirrors_per_task,
                tuple(weights.tolist()),
                weight_diag_tuple=weight_diag_tuple,
                joint_limit_avoidance=float(joint_limit_avoidance))
        solver_fn = _jit_cache[cache_key]

        final_opt, success, combined_err = solver_fn(
            init_opt_jax, target_pos_stack, target_rot_stack)

        # Attempts-per-pose selection back on host.
        if attempts_per_pose > 1:
            opt_np = np.asarray(final_opt)
            success_np = np.asarray(success)
            err_np = np.asarray(combined_err)
            opt_rs = opt_np.reshape(n_targets, attempts_per_pose, union_n_opt)
            success_rs = success_np.reshape(n_targets, attempts_per_pose)
            err_rs = err_np.reshape(n_targets, attempts_per_pose)
            best_idx = np.zeros(n_targets, dtype=np.int32)
            for i in range(n_targets):
                if np.any(success_rs[i]):
                    cands = np.where(success_rs[i])[0]
                    best_idx[i] = cands[np.argmin(err_rs[i, cands])]
                else:
                    best_idx[i] = np.argmin(err_rs[i])
            sols = opt_rs[np.arange(n_targets), best_idx]
            succ = success_rs[np.arange(n_targets), best_idx]
            errs = err_rs[np.arange(n_targets), best_idx]
            if return_all_attempts:
                return sols, succ, errs, _group_attempts(
                    opt_np, success_np, err_np, n_targets, attempts_per_pose)
            return sols, succ, errs

        final_opt_np = np.asarray(final_opt)
        success_np_out = np.asarray(success)
        err_np_out = np.asarray(combined_err)
        if return_all_attempts:
            return (final_opt_np, success_np_out, err_np_out,
                    _group_attempts(final_opt_np, success_np_out, err_np_out,
                                    n_targets, attempts_per_pose))
        return final_opt_np, success_np_out, err_np_out

    solve.union_n_opt = union_n_opt
    solve.joint_limits_lower = np.asarray(
        union_info['union_joint_limits_lower'])
    solve.joint_limits_upper = np.asarray(
        union_info['union_joint_limits_upper'])
    solve.fk_params_list = fk_params_list
    solve.union_info = union_info
    solve.n_tasks = n_tasks
    solve.backend_name = 'jax'
    solve.multi_ee = True
    return solve


def compute_geometric_jacobian_jax(joint_angles, fk_params, return_non_mimic=True):
    """Compute the geometric Jacobian using JAX.

    Computes the 6xN Jacobian matrix where:
    - Rows 0-2: Linear velocity Jacobian
    - Rows 3-5: Angular velocity Jacobian

    For revolute joint i: J_v[:,i] = z_i × (p_ee - p_i), J_ω[:,i] = z_i
    For prismatic joint i: J_v[:,i] = z_i, J_ω[:,i] = 0

    Parameters
    ----------
    joint_angles : jax array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters.
    return_non_mimic : bool
        If True, return Jacobian for non-mimic joints only (with mimic
        contributions folded in). Default True.

    Returns
    -------
    jacobian : jax array
        Geometric Jacobian (6, n_opt) where n_opt is non-mimic joint count.
    ee_pos : jax array
        End-effector position (3,).
    ee_rot : jax array
        End-effector rotation (3, 3).
    """
    import jax.numpy as jnp

    n_joints = fk_params['n_joints']
    joint_axes = fk_params['joint_axes']
    joint_types = fk_params['joint_types']
    link_translations = fk_params['link_translations']
    link_rotations = fk_params['link_rotations']
    base_position = fk_params['base_position']
    base_rotation = fk_params['base_rotation']
    ee_offset_position = fk_params['ee_offset_position']
    ee_offset_rotation = fk_params['ee_offset_rotation']
    ref_angles = fk_params['ref_angles']

    # Get mimic joint info
    mimic_parent_indices = fk_params.get(
        'mimic_parent_indices', np.array([-1] * n_joints))
    mimic_multipliers = fk_params.get('mimic_multipliers', np.ones(n_joints))
    mimic_offsets = fk_params.get('mimic_offsets', np.zeros(n_joints))

    # Handle mimic joints: compute effective joint angles
    effective_angles = []
    for i in range(n_joints):
        parent_idx = mimic_parent_indices[i]
        if parent_idx >= 0:
            # Mimic joint: angle = parent_angle * multiplier + offset
            parent_angle = joint_angles[parent_idx]
            effective_angle = parent_angle * mimic_multipliers[i] + mimic_offsets[i]
            effective_angles.append(effective_angle)
        else:
            # Regular joint
            effective_angles.append(joint_angles[i])
    joint_angles = jnp.stack(effective_angles)

    # Compute FK and joint positions/axes in world frame
    current_pos = jnp.array(base_position)
    current_rot = jnp.array(base_rotation)

    joint_positions = []
    joint_axes_world = []

    for i in range(n_joints):
        # Apply link transform
        link_trans = jnp.array(link_translations[i])
        link_rot = jnp.array(link_rotations[i])
        current_pos = current_pos + current_rot @ link_trans
        current_rot = current_rot @ link_rot

        # Store joint position and axis in world frame
        joint_positions.append(current_pos.copy())
        axis_local = jnp.array(joint_axes[i])
        joint_axes_world.append(current_rot @ axis_local)

        # Apply joint rotation/translation
        angle = joint_angles[i] - ref_angles[i]
        if joint_types[i] in ('revolute', 'continuous'):
            # Rodrigues formula for rotation
            axis = axis_local / (jnp.linalg.norm(axis_local) + 1e-10)
            K = jnp.array([
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0]
            ])
            joint_rot = (jnp.eye(3) + jnp.sin(angle) * K
                         + (1 - jnp.cos(angle)) * (K @ K))
            current_rot = current_rot @ joint_rot
        else:  # prismatic
            current_pos = current_pos + current_rot @ (axis_local * angle)

    # Apply end-effector offset
    ee_pos = current_pos + current_rot @ jnp.array(ee_offset_position)
    ee_rot = current_rot @ jnp.array(ee_offset_rotation)

    # Compute full Jacobian columns (all joints)
    J_v_full = jnp.zeros((3, n_joints))
    J_w_full = jnp.zeros((3, n_joints))

    for i in range(n_joints):
        z_i = joint_axes_world[i]
        p_i = joint_positions[i]

        if joint_types[i] in ('revolute', 'continuous'):
            # J_v = z × (p_ee - p_i)
            r = ee_pos - p_i
            j_v = jnp.cross(z_i, r)
            j_w = z_i
        else:  # prismatic
            j_v = z_i
            j_w = jnp.zeros(3)

        J_v_full = J_v_full.at[:, i].set(j_v)
        J_w_full = J_w_full.at[:, i].set(j_w)

    J_full = jnp.vstack([J_v_full, J_w_full])

    if not return_non_mimic:
        return J_full, ee_pos, ee_rot

    # Fold mimic joint contributions into parent joints
    # For mimic joint i with parent p: dq_i = multiplier * dq_p
    # So J[:,p] += multiplier * J[:,i]
    non_mimic_indices = [i for i in range(n_joints) if mimic_parent_indices[i] < 0]
    n_opt = len(non_mimic_indices)

    # Build mapping from full joint index to non-mimic index
    full_to_opt = {}
    for opt_idx, full_idx in enumerate(non_mimic_indices):
        full_to_opt[full_idx] = opt_idx

    # Create reduced Jacobian
    J_opt = jnp.zeros((6, n_opt))
    for i in range(n_joints):
        parent_idx = mimic_parent_indices[i]
        if parent_idx < 0:
            # Non-mimic joint
            opt_idx = full_to_opt[i]
            J_opt = J_opt.at[:, opt_idx].set(J_opt[:, opt_idx] + J_full[:, i])
        else:
            # Mimic joint - add contribution to parent
            if parent_idx in full_to_opt:
                opt_idx = full_to_opt[parent_idx]
                multiplier = mimic_multipliers[i]
                J_opt = J_opt.at[:, opt_idx].set(
                    J_opt[:, opt_idx] + multiplier * J_full[:, i])

    return J_opt, ee_pos, ee_rot


def _create_dynamic_limit_clipper_jax(fk_params, non_mimic_indices):
    """Create a JIT-compatible function for dynamic joint limit clipping in JAX.

    Parameters
    ----------
    fk_params : dict
        FK parameters containing dynamic_limit_tables.
    non_mimic_indices : numpy.ndarray
        Indices of non-mimic joints in the full joint array.

    Returns
    -------
    callable or None
        JAX-compatible function that applies dynamic limits, or None if none.
    """
    import jax.numpy as jnp

    dynamic_tables = fk_params.get('dynamic_limit_tables', [])

    if not dynamic_tables:
        return None

    # Build a mapping from full joint index to non-mimic index
    full_to_opt = {int(full_idx): opt_idx
                   for opt_idx, full_idx in enumerate(non_mimic_indices)}

    # Preprocess the dynamic limit tables for JAX
    limit_infos = []
    for table in dynamic_tables:
        dep_idx = table['dependent_joint_index']
        tgt_idx = table['target_joint_index']

        # Check if both joints are in the optimization variables
        if dep_idx not in full_to_opt or tgt_idx not in full_to_opt:
            continue

        dep_opt_idx = full_to_opt[dep_idx]
        tgt_opt_idx = full_to_opt[tgt_idx]

        # Convert to JAX arrays
        sample_angles = jnp.array(table['sample_angles'])
        min_angles = jnp.array(table['min_angles'])
        max_angles = jnp.array(table['max_angles'])

        limit_infos.append({
            'dep_opt_idx': dep_opt_idx,
            'tgt_opt_idx': tgt_opt_idx,
            'sample_angles': sample_angles,
            'min_angles': min_angles,
            'max_angles': max_angles,
        })

    if not limit_infos:
        return None

    # Find the feasible boundary for target joint (where max >= min)
    def find_feasible_target_range_jax(sample_angles, min_angles, max_angles):
        """Find range of target angles where dependent joint has valid limits."""
        feasibility = max_angles >= min_angles
        # Find first and last feasible indices
        indices = jnp.arange(len(sample_angles))
        feasible_indices = jnp.where(feasibility, indices, jnp.inf)
        first_feasible = jnp.min(feasible_indices)
        feasible_indices_rev = jnp.where(feasibility, indices, -jnp.inf)
        last_feasible = jnp.max(feasible_indices_rev)

        # Get corresponding angles
        first_idx = jnp.clip(first_feasible, 0, len(sample_angles) - 1).astype(int)
        last_idx = jnp.clip(last_feasible, 0, len(sample_angles) - 1).astype(int)
        return sample_angles[first_idx], sample_angles[last_idx]

    # Precompute feasible ranges
    feasible_ranges = []
    for info in limit_infos:
        target_min, target_max = find_feasible_target_range_jax(
            info['sample_angles'], info['min_angles'], info['max_angles'])
        feasible_ranges.append((float(target_min), float(target_max)))

    def apply_single_pass(result):
        """Apply one pass of dynamic limit clipping."""
        for i, info in enumerate(limit_infos):
            dep_idx = info['dep_opt_idx']
            tgt_idx = info['tgt_opt_idx']
            sample_angles = info['sample_angles']
            min_angles = info['min_angles']
            max_angles = info['max_angles']

            # First, clip target joint to feasible range
            target_min, target_max = feasible_ranges[i]
            result = result.at[:, tgt_idx].set(
                jnp.clip(result[:, tgt_idx], target_min, target_max))

            # Get target joint angles for all batch elements
            target_angles = result[:, tgt_idx]

            # Compute dynamic limits using jnp.interp (vectorized)
            dynamic_min = jnp.interp(target_angles, sample_angles, min_angles)
            dynamic_max = jnp.interp(target_angles, sample_angles, max_angles)

            # Clip the dependent joint
            dep_angles = result[:, dep_idx]
            clipped = jnp.clip(dep_angles, dynamic_min, dynamic_max)
            result = result.at[:, dep_idx].set(clipped)

        return result

    def apply_dynamic_limits(opt_angles):
        """Apply dynamic joint limits based on target joint angles (JAX version).

        Parameters
        ----------
        opt_angles : jax.Array
            Optimization variables (batch, n_opt).

        Returns
        -------
        jax.Array
            Clipped optimization variables.
        """
        # Iterate multiple passes for bidirectional dependencies
        # (e.g., joint A depends on joint B AND joint B depends on joint A)
        result = opt_angles
        for _ in range(10):
            result = apply_single_pass(result)
        return result

    return apply_dynamic_limits


def _create_jax_jacobian_solver(fk_params, backend):
    """Create a JAX-based Jacobian IK solver with full JIT compilation.

    This solver uses damped least-squares with the analytical Jacobian,
    fully JIT-compiled using lax.fori_loop with batched operations for
    maximum performance.

    Parameters
    ----------
    fk_params : dict
        FK parameters from extract_fk_parameters.
    backend : object
        JAX backend instance.

    Returns
    -------
    callable
        Solver function.
    """
    import jax
    from jax import lax
    import jax.numpy as jnp

    n_joints = fk_params['n_joints']

    # Get mimic joint info using helper
    (mimic_parent_indices, mimic_multipliers, mimic_offsets,
     non_mimic_indices, n_opt) = _get_mimic_joint_info(fk_params)

    # Joint limits for non-mimic joints
    joint_limits_lower = jnp.array(fk_params['joint_limits_lower'][non_mimic_indices])
    joint_limits_upper = jnp.array(fk_params['joint_limits_upper'][non_mimic_indices])
    joint_limits_lower_np = fk_params['joint_limits_lower'][non_mimic_indices]
    joint_limits_upper_np = fk_params['joint_limits_upper'][non_mimic_indices]
    unbounded_opt = fk_params.get(
        'joint_limits_unbounded',
        np.zeros(len(joint_limits_lower_np), dtype=bool))[non_mimic_indices]

    non_mimic_indices_jax = jnp.array(non_mimic_indices.astype(np.int32))

    # Create dynamic limit clipper if there are dynamic limits
    dynamic_clipper = _create_dynamic_limit_clipper_jax(fk_params, non_mimic_indices)

    # JIT cache for different parameters
    _jit_cache = {}

    def _create_batched_solver_fn(max_iterations, damping, pos_threshold,
                                  rot_threshold, pos_mask_arr, rot_mask_arr,
                                  rotation_mirror, weight_diag_tuple=None,
                                  trans_tol_tuple=None, rot_tol_tuple=None):
        """Create JIT-compiled batched Jacobian solver using fori_loop.

        ``weight_diag_tuple`` is either None (unweighted DLS) or a tuple
        of floats of length ``n_opt`` specifying the per-opt-variable
        weights for a weighted DLS update ``Δq = W J^T (J W J^T + λI)^-1 e``.

        ``trans_tol_tuple`` and ``rot_tol_tuple`` are either None or
        3-tuples of per-axis tolerances; an axis whose error is within its
        tolerance is treated as reached and stops driving the solve.
        """
        pos_mask = jnp.array(pos_mask_arr)
        rot_mask = jnp.array(rot_mask_arr)
        trans_tol = (None if trans_tol_tuple is None
                     else jnp.array(trans_tol_tuple))
        rot_tol = (None if rot_tol_tuple is None
                   else jnp.array(rot_tol_tuple))

        pos_mask_sum = float(np.sum(pos_mask_arr))
        rot_mask_sum = float(np.sum(rot_mask_arr))
        has_pos_constraint = pos_mask_sum > 0
        has_rot_constraint = rot_mask_sum > 0

        # Mirror rotation matrix
        mirror_rot_np = _create_mirror_rotation_matrix(rotation_mirror)
        mirror_rot = jnp.array(mirror_rot_np) if mirror_rot_np is not None else None

        # Determine active Jacobian rows
        active_rows = []
        if has_pos_constraint:
            for i in range(3):
                if pos_mask_arr[i] > 0:
                    active_rows.append(i)
        if has_rot_constraint:
            active_rows.extend([3, 4, 5])
        active_rows_jax = jnp.array(active_rows, dtype=jnp.int32)
        n_active = len(active_rows)

        damping_eye = damping * jnp.eye(n_active)

        # Per-opt-variable weight vector for weighted DLS (None = uniform).
        if weight_diag_tuple is None:
            weight_diag_jax = None
        else:
            weight_diag_jax = jnp.array(np.asarray(
                weight_diag_tuple, dtype=np.float64))

        # Precompute FK constants as JAX arrays for use inside JIT
        _translations = [jnp.array(fk_params['link_translations'][i])
                         for i in range(n_joints)]
        _local_rotations = [jnp.array(fk_params['link_rotations'][i])
                            for i in range(n_joints)]
        _axes = [jnp.array(fk_params['joint_axes'][i])
                 for i in range(n_joints)]
        _base_pos = jnp.array(fk_params['base_position'])
        _base_rot = jnp.array(fk_params['base_rotation'])
        _ref_angles = fk_params['ref_angles']
        _joint_types = fk_params['joint_types']
        _ee_offset_pos = jnp.array(fk_params['ee_offset_position'])
        _ee_offset_rot = jnp.array(fk_params['ee_offset_rotation'])

        # Precompute Rodrigues constants per joint
        _joint_K = []
        _joint_K2 = []
        for i in range(n_joints):
            axis = np.array(fk_params['joint_axes'][i])
            axis_norm = axis / (np.linalg.norm(axis) + 1e-10)
            K = skew_symmetric_matrix(axis_norm)
            _joint_K.append(jnp.array(K))
            _joint_K2.append(jnp.array(K @ K))

        # Precompute mimic joint info as Python ints for static conditionals
        _mimic_parents = [int(mimic_parent_indices[i]) for i in range(n_joints)]
        _mimic_mults = [float(mimic_multipliers[i]) for i in range(n_joints)]
        _mimic_offs = [float(mimic_offsets[i]) for i in range(n_joints)]

        # Build opt-index mapping
        _full_to_opt = {}
        for opt_idx, full_idx in enumerate(non_mimic_indices):
            _full_to_opt[int(full_idx)] = opt_idx

        def _compute_jac_fk(opt_angles_batch):
            """Batched Jacobian+FK with static data captured from closure."""
            batch_size = opt_angles_batch.shape[0]

            # Expand to full angles
            full_angles = jnp.zeros((batch_size, n_joints))
            full_angles = full_angles.at[:, non_mimic_indices_jax].set(
                opt_angles_batch)
            for i in range(n_joints):
                if _mimic_parents[i] >= 0:
                    full_angles = full_angles.at[:, i].set(
                        full_angles[:, _mimic_parents[i]] * _mimic_mults[i]
                        + _mimic_offs[i])

            # FK with joint position/axis tracking
            current_pos = jnp.tile(_base_pos, (batch_size, 1))
            current_rot = jnp.tile(_base_rot, (batch_size, 1, 1))

            joint_positions = []
            joint_axes_world = []

            for i in range(n_joints):
                current_pos = current_pos + jnp.einsum(
                    'bij,j->bi', current_rot, _translations[i])
                current_rot = jnp.einsum(
                    'bij,jk->bik', current_rot, _local_rotations[i])

                joint_positions.append(current_pos)
                joint_axes_world.append(jnp.einsum(
                    'bij,j->bi', current_rot, _axes[i]))

                delta = full_angles[:, i] - _ref_angles[i]
                if _joint_types[i] == 'prismatic':
                    current_pos = current_pos + jnp.einsum(
                        'bij,j,b->bi', current_rot, _axes[i], delta)
                else:
                    c = jnp.cos(delta)[:, None, None]
                    s = jnp.sin(delta)[:, None, None]
                    joint_rots = jnp.eye(3) + s * _joint_K[i] + (
                        1 - c) * _joint_K2[i]
                    current_rot = jnp.einsum(
                        'bij,bjk->bik', current_rot, joint_rots)

            ee_pos = current_pos + jnp.einsum(
                'bij,j->bi', current_rot, _ee_offset_pos)
            ee_rot = jnp.einsum(
                'bij,jk->bik', current_rot, _ee_offset_rot)

            # Jacobian columns
            J_v = jnp.zeros((batch_size, 3, n_joints))
            J_w = jnp.zeros((batch_size, 3, n_joints))
            for i in range(n_joints):
                z_i = joint_axes_world[i]
                p_i = joint_positions[i]
                if _joint_types[i] in ('revolute', 'continuous'):
                    jv = jnp.cross(z_i, ee_pos - p_i)
                    jw = z_i
                else:
                    jv = z_i
                    jw = jnp.zeros_like(z_i)
                J_v = J_v.at[:, :, i].set(jv)
                J_w = J_w.at[:, :, i].set(jw)

            J_full = jnp.concatenate([J_v, J_w], axis=1)

            # Fold mimic contributions
            J_opt = jnp.zeros((batch_size, 6, n_opt))
            for i in range(n_joints):
                if _mimic_parents[i] < 0:
                    opt_idx = _full_to_opt[i]
                    J_opt = J_opt.at[:, :, opt_idx].add(J_full[:, :, i])
                else:
                    parent = _mimic_parents[i]
                    if parent in _full_to_opt:
                        opt_idx = _full_to_opt[parent]
                        J_opt = J_opt.at[:, :, opt_idx].add(
                            _mimic_mults[i] * J_full[:, :, i])

            return J_opt, ee_pos, ee_rot, full_angles

        def solve_batched(init_opt_angles, target_pos, target_rot,
                          box_lower, box_upper):
            """Solve batch IK using fori_loop with batched operations."""

            def body_fn(i, opt_angles):
                J_opt, pos, rot, _ = _compute_jac_fk(opt_angles)

                # Position error: (batch, 3)
                pos_err = (target_pos - pos) * pos_mask
                if trans_tol is not None:
                    pos_err = _apply_translation_tolerance(
                        pos_err, target_rot, trans_tol, xp=jnp)

                # Rotation error in local frame, masked, rotated to world
                # Use SO(3) logarithmic map for better accuracy
                if has_rot_constraint:
                    rot_err_local = rotation_error_so3_log_batch(rot, target_rot)

                    if mirror_rot is not None:
                        target_rot_m = target_rot @ mirror_rot
                        rot_err_local_m = rotation_error_so3_log_batch(
                            rot, target_rot_m)
                        frob_direct = jnp.sum(
                            (target_rot - rot) ** 2, axis=(1, 2))
                        frob_mirror = jnp.sum(
                            (target_rot_m - rot) ** 2, axis=(1, 2))
                        use_mirror = (frob_mirror < 0.8 * frob_direct)[
                            :, None]
                        rot_err_local = jnp.where(
                            use_mirror, rot_err_local_m, rot_err_local)

                    rot_err_local_masked = rot_err_local * rot_mask
                    if rot_tol is not None:
                        rot_err_local_masked = _apply_rotation_tolerance(
                            rot_err_local_masked, rot_tol, xp=jnp)
                    rot_err_world = jnp.einsum(
                        'bij,bj->bi', rot, rot_err_local_masked)
                else:
                    rot_err_world = jnp.zeros_like(pos_err)

                # Full error: (batch, 6)
                full_err = jnp.concatenate([pos_err, rot_err_world], axis=1)

                # Select active rows
                err = full_err[:, active_rows_jax]
                J = J_opt[:, active_rows_jax, :]

                if weight_diag_jax is None:
                    # Damped least squares: (batch, n_opt)
                    JJT = jnp.matmul(
                        J, jnp.transpose(J, (0, 2, 1))) + damping_eye
                    solved = jnp.linalg.solve(
                        JJT, err[..., jnp.newaxis]).squeeze(-1)
                    delta_q = jnp.einsum('bji,bj->bi', J, solved)
                else:
                    # Weighted DLS: Δq = W J^T (J W J^T + λI)^{-1} e.
                    JW = J * weight_diag_jax
                    JWJT = jnp.matmul(
                        JW, jnp.transpose(J, (0, 2, 1))) + damping_eye
                    solved = jnp.linalg.solve(
                        JWJT, err[..., jnp.newaxis]).squeeze(-1)
                    delta_q = jnp.einsum('bji,bj->bi', JW, solved)

                new_opt = opt_angles + delta_q
                new_opt = jnp.clip(new_opt, box_lower, box_upper)

                # Apply dynamic joint limits if present
                if dynamic_clipper is not None:
                    new_opt = dynamic_clipper(new_opt)

                return new_opt

            # Run fixed-iteration loop
            final_opt = lax.fori_loop(0, max_iterations, body_fn,
                                      init_opt_angles)

            # Final clipping to ensure dynamic limits are satisfied
            if dynamic_clipper is not None:
                final_opt = dynamic_clipper(final_opt)

            # Compute final errors
            _, pos_final, rot_final, final_full = _compute_jac_fk(final_opt)

            # Position error
            pos_err_vec = (target_pos - pos_final) * pos_mask
            if trans_tol is not None:
                pos_err_vec = _apply_translation_tolerance(
                    pos_err_vec, target_rot, trans_tol, xp=jnp)
            pos_err_final = jnp.sqrt(jnp.sum(pos_err_vec ** 2, axis=1))

            # Rotation error using SO(3) logarithmic map
            if has_rot_constraint:
                rot_err_local = rotation_error_so3_log_batch(rot_final, target_rot)
                rot_err_masked = rot_err_local * rot_mask
                if rot_tol is not None:
                    rot_err_masked = _apply_rotation_tolerance(
                        rot_err_masked, rot_tol, xp=jnp)
                rot_err_final = jnp.sqrt(jnp.sum(
                    rot_err_masked ** 2, axis=1))

                if mirror_rot is not None:
                    target_rot_m = target_rot @ mirror_rot
                    rot_err_local_m = rotation_error_so3_log_batch(
                        rot_final, target_rot_m)
                    rot_err_masked_m = rot_err_local_m * rot_mask
                    if rot_tol is not None:
                        rot_err_masked_m = _apply_rotation_tolerance(
                            rot_err_masked_m, rot_tol, xp=jnp)
                    rot_err_m = jnp.sqrt(jnp.sum(
                        rot_err_masked_m ** 2, axis=1))
                    rot_err_final = jnp.minimum(rot_err_final, rot_err_m)
            else:
                rot_err_final = jnp.zeros_like(pos_err_final)

            combined_err = pos_err_final + rot_err_final

            if has_pos_constraint and has_rot_constraint:
                success = (pos_err_final < pos_threshold) & (
                    rot_err_final < rot_threshold)
            elif has_pos_constraint:
                success = pos_err_final < pos_threshold
            elif has_rot_constraint:
                success = rot_err_final < rot_threshold
            else:
                success = jnp.ones(pos_err_final.shape[0], dtype=bool)

            return final_full, success, combined_err

        return jax.jit(solve_batched)

    def solve(target_positions, target_rotations,
              initial_angles=None,
              max_iterations=30,
              damping=0.01,
              pos_threshold=0.001,
              rot_threshold=0.1,
              position_mask=True,
              rotation_mask=True,
              rotation_mirror=None,
              translation_tolerance=None,
              rotation_tolerance=None,
              attempts_per_pose=1,
              random_initial_range=0.7,
              retry_seed='random',
              use_current_angles=True,
              select_closest_to_initial=False,
              joint_weights=None,
              return_all_attempts=False,
              **kwargs):
        """Solve batch IK using Jacobian-based method.

        Parameters
        ----------
        target_positions : array-like
            Target positions (N, 3).
        target_rotations : array-like
            Target rotation matrices (N, 3, 3).
        initial_angles : array-like, optional
            Initial joint angles.
        max_iterations : int
            Maximum iterations (default 30, typically sufficient).
        damping : float
            Damping factor for least squares (default 0.01).
        pos_threshold : float
            Position error threshold for success.
        rot_threshold : float
            Rotation error threshold for success.
        translation_tolerance : sequence of 3 floats or None
            Per-axis position tolerance, in metres, measured along the
            target frame's own axes. An axis whose error is within its
            tolerance is treated as reached.
        rotation_tolerance : sequence of 3 floats or None
            Per-axis rotation tolerance, in radians, measured in the move
            target's local frame. An axis whose error is within its
            tolerance is treated as reached.
        random_initial_range : float
            Width of a retry's draw as a fraction of each joint's span.
        retry_seed : str
            ``'random'`` draws retries from the middle of the joint range,
            ``'current'`` draws them around the caller's seed.
        position_mask, rotation_mask, rotation_mirror, attempts_per_pose,
        use_current_angles, select_closest_to_initial : same as gradient descent solver.
        return_all_attempts : bool
            If True, append a fourth return value: a dict with the result
            of *every* attempt, keyed ``'solutions'``
            ``(n_targets, attempts_per_pose, n_cols)``, ``'success'`` and
            ``'errors'`` ``(n_targets, attempts_per_pose)``. The first three
            return values are unchanged.

        Returns
        -------
        tuple
            (solutions, success_flags, combined_errors)
        """
        target_positions = backend.array(np.asarray(target_positions, dtype=np.float64))
        target_rotations = backend.array(np.asarray(target_rotations, dtype=np.float64))
        n_targets = target_positions.shape[0]

        # Handle initial angles
        if initial_angles is None:
            init = (joint_limits_lower + joint_limits_upper) / 2
            base_initial_opt_angles = backend.stack([init] * n_targets)
            base_seed_np = None
        else:
            initial_angles = backend.array(np.asarray(initial_angles, dtype=np.float64))
            if len(initial_angles.shape) == 1:
                initial_angles = backend.stack([initial_angles] * n_targets)
            base_initial_opt_angles = initial_angles[:, non_mimic_indices]
            base_seed_np = backend.to_numpy(base_initial_opt_angles)

        # Continuous joints get their half-turn box centred on the seed.
        seed_for_box = base_seed_np if (
            base_seed_np is not None
            and (attempts_per_pose == 1 or use_current_angles)) else None
        row_lower_np, row_upper_np = _seed_centred_limits(
            joint_limits_lower_np, joint_limits_upper_np, unbounded_opt,
            seed_for_box, n_targets)

        # Handle multiple attempts
        if attempts_per_pose > 1:
            target_positions_np = backend.to_numpy(target_positions)
            target_rotations_np = backend.to_numpy(target_rotations)
            expanded_target_positions_np = np.repeat(
                target_positions_np, attempts_per_pose, axis=0)
            expanded_target_rotations_np = np.repeat(
                target_rotations_np, attempts_per_pose, axis=0)

            base_initial_np = backend.to_numpy(base_initial_opt_angles)

            row_lower_np = np.repeat(row_lower_np, attempts_per_pose, axis=0)
            row_upper_np = np.repeat(row_upper_np, attempts_per_pose, axis=0)
            all_initial = _retry_seed_angles(
                row_lower_np, row_upper_np,
                base_initial_np if use_current_angles else None,
                attempts_per_pose, random_initial_range, retry_seed)

            initial_opt_angles = backend.array(all_initial.astype(np.float64))
            target_positions_solve = backend.array(
                expanded_target_positions_np.astype(np.float64))
            target_rotations_solve = backend.array(
                expanded_target_rotations_np.astype(np.float64))
        else:
            initial_opt_angles = base_initial_opt_angles
            target_positions_solve = target_positions
            target_rotations_solve = target_rotations

        # Normalize masks
        pos_mask_arr = normalize_axis_mask(position_mask)
        rot_mask_arr = normalize_axis_mask(rotation_mask)

        # Resolve optional joint_weights into a hashable tuple; None or
        # uniform-1 collapses to the unweighted fast path.
        if joint_weights is None:
            weight_diag_tuple = None
        else:
            weight_diag_arr = np.asarray(joint_weights, dtype=np.float64)
            if weight_diag_arr.shape != (n_opt,):
                raise ValueError(
                    "joint_weights must have shape ({},), got {}".format(
                        n_opt, weight_diag_arr.shape))
            if np.any(weight_diag_arr <= 0):
                raise ValueError("joint_weights must be strictly positive")
            if np.allclose(weight_diag_arr, 1.0):
                weight_diag_tuple = None
            else:
                weight_diag_tuple = tuple(float(w) for w in weight_diag_arr)

        # Get or create JIT-compiled solver
        trans_tol = _normalize_axis_tolerance(translation_tolerance)
        rot_tol = _normalize_axis_tolerance(rotation_tolerance)
        trans_tol_tuple = None if trans_tol is None else tuple(trans_tol)
        rot_tol_tuple = None if rot_tol is None else tuple(rot_tol)

        cache_key = (max_iterations, damping, pos_threshold, rot_threshold,
                     tuple(pos_mask_arr), tuple(rot_mask_arr),
                     rotation_mirror, weight_diag_tuple,
                     trans_tol_tuple, rot_tol_tuple)
        if cache_key not in _jit_cache:
            _jit_cache[cache_key] = _create_batched_solver_fn(
                max_iterations, damping, pos_threshold, rot_threshold,
                pos_mask_arr, rot_mask_arr, rotation_mirror,
                weight_diag_tuple=weight_diag_tuple,
                trans_tol_tuple=trans_tol_tuple,
                rot_tol_tuple=rot_tol_tuple)

        solver_fn = _jit_cache[cache_key]

        # Solve
        all_solutions, all_success, all_errors = solver_fn(
            initial_opt_angles, target_positions_solve, target_rotations_solve,
            backend.array(row_lower_np), backend.array(row_upper_np))

        # Select best from multiple attempts
        if attempts_per_pose > 1:
            all_solutions_np = backend.to_numpy(all_solutions)
            all_success_np = backend.to_numpy(all_success)
            all_errors_np = backend.to_numpy(all_errors)

            solutions, success_flags, errors = _select_best_attempts(
                all_solutions_np, all_success_np, all_errors_np,
                n_targets, attempts_per_pose, n_joints,
                select_closest_to_initial, initial_angles)

            selected = (backend.array(solutions),
                        backend.array(success_flags),
                        backend.array(errors))
        else:
            selected = (all_solutions, all_success, all_errors)

        if return_all_attempts:
            # Only pay for the device -> host transfer when it is asked for;
            # with a single attempt the arrays are still on the device here.
            return selected + (_group_attempts(
                backend.to_numpy(all_solutions),
                backend.to_numpy(all_success),
                backend.to_numpy(all_errors),
                n_targets, attempts_per_pose),)
        return selected

    # Attach metadata
    solve.n_joints = n_joints
    solve.joint_limits_lower = fk_params['joint_limits_lower']
    solve.joint_limits_upper = fk_params['joint_limits_upper']
    solve.fk_params = fk_params
    solve.backend = backend
    solve.method = 'jacobian'

    return solve


def create_batch_ik_solver(robot_model, link_list, move_target,
                           backend_name='jax', method='jacobian'):
    """Create a high-performance batch IK solver.

    This is the recommended way to solve batch IK problems. It:
    1. Extracts FK parameters from the robot model
    2. Creates a backend-specific optimized solver
    3. Returns a batch solver that uses vmap and jit for parallelization

    Parameters
    ----------
    robot_model : RobotModel
        Robot model.
    link_list : list
        List of links in the kinematic chain.
    move_target : CascadedCoords
        End effector coordinates.
    backend_name : str
        Backend to use ('jax', 'numpy'). Default is 'jax'.
    method : str
        IK solving method. Default is 'jacobian'.
        - 'jacobian': Uses damped least-squares with analytical Jacobian.
          Faster convergence (typically 30 iterations), fully JIT-compiled.
          Recommended for most use cases.
        - 'gradient_descent': Uses gradient descent optimization.
          More flexible for custom cost functions but slower convergence.

    Returns
    -------
    callable
        Batch IK solver function with signature:
        solve(target_positions, target_rotations, initial_angles=None,
              max_iterations=30, damping=0.01,  # for jacobian method
              position_mask=True, rotation_mask=True) -> (solutions, success, errors)

    Examples
    --------
    >>> # Jacobian-based solver (default, fastest)
    >>> solver = create_batch_ik_solver(robot, link_list, move_target)
    >>> solutions, success, errors = solver(target_positions, target_rotations)
    >>> # Gradient descent solver
    >>> solver = create_batch_ik_solver(robot, link_list, move_target,
    ...                                  method='gradient_descent')
    >>> solutions, success, errors = solver(
    ...     target_positions, target_rotations,
    ...     position_mask='xy',  # constrain x, y position only
    ...     rotation_mask='x',   # constrain x-axis direction only
    ... )
    """
    import numpy as np

    from skrobot.backend import get_backend

    # Detect multi-EE mode: link_list is a list of link_lists and
    # move_target is a list of end-effector coords (same length).
    is_multi_ee = (isinstance(link_list, list) and len(link_list) > 0
                   and isinstance(link_list[0], list))
    if is_multi_ee:
        if not (isinstance(move_target, list)
                and len(move_target) == len(link_list)):
            raise ValueError(
                "For multi-EE batch IK, move_target must be a list of the "
                "same length as link_list (got move_target type "
                "{} with length {}, link_list length {})"
                .format(type(move_target).__name__,
                        len(move_target) if hasattr(move_target, '__len__') else 'N/A',
                        len(link_list)))
        fk_params_list = [extract_fk_parameters(robot_model, ll, mt)
                          for ll, mt in zip(link_list, move_target)]
        union_info = _build_union_joint_mapping(link_list, fk_params_list)
        if backend_name == 'numpy':
            return _create_numpy_multi_ee_solver(fk_params_list, union_info)
        if backend_name == 'jax':
            return _create_jax_multi_ee_solver(fk_params_list, union_info)
        raise NotImplementedError(
            "Multi-EE batch IK on backend {!r} is not yet implemented; "
            "use backend_name='numpy' or 'jax'.".format(backend_name))

    # Extract FK parameters
    fk_params = extract_fk_parameters(robot_model, link_list, move_target)

    # Use optimized NumPy solver for numpy backend
    if backend_name == 'numpy':
        return _create_numpy_optimized_solver(fk_params)

    backend = get_backend(backend_name)

    # Use Jacobian-based solver for JAX (faster)
    if method == 'jacobian' and backend_name == 'jax':
        return _create_jax_jacobian_solver(fk_params, backend)

    # Fall through to gradient descent solver
    if method not in ('jacobian', 'gradient_descent'):
        raise ValueError(f"Unknown method: {method}. Use 'jacobian' or 'gradient_descent'.")

    n_joints = fk_params['n_joints']

    # Identify non-mimic joints (these are the actual optimization variables)
    (mimic_parent_indices, mimic_multipliers, mimic_offsets,
     non_mimic_indices, _) = _get_mimic_joint_info(fk_params)

    # Get joint limits for non-mimic joints only
    joint_limits_lower = backend.array(fk_params['joint_limits_lower'][non_mimic_indices])
    joint_limits_upper = backend.array(fk_params['joint_limits_upper'][non_mimic_indices])

    # JIT cache for different iteration counts
    _jit_cache = {}

    # Precompute arrays for expanding opt angles to full angles
    _non_mimic_indices_arr = backend.array(non_mimic_indices)
    _mimic_parent_indices_arr = backend.array(mimic_parent_indices)
    _mimic_multipliers_arr = backend.array(mimic_multipliers)
    _mimic_offsets_arr = backend.array(mimic_offsets)

    def _expand_to_full_angles(opt_angles):
        """Expand optimization variables to full joint angles including mimic joints."""
        # Create full angles array
        full_angles = backend.zeros(n_joints)

        # Fill in non-mimic joints
        for i, opt_idx in enumerate(non_mimic_indices):
            if backend.name == 'jax':
                full_angles = full_angles.at[opt_idx].set(opt_angles[i])
            else:
                full_angles[opt_idx] = opt_angles[i]

        # Fill in mimic joints based on their parent values
        for i in range(n_joints):
            parent_idx = mimic_parent_indices[i]
            if parent_idx >= 0:
                mimic_angle = full_angles[parent_idx] * mimic_multipliers[i] + mimic_offsets[i]
                if backend.name == 'jax':
                    full_angles = full_angles.at[i].set(mimic_angle)
                else:
                    full_angles[i] = mimic_angle

        return full_angles

    def _create_solver_fn(max_iterations, learning_rate, pos_weight, rot_weight,
                          pos_threshold, rot_threshold, pos_mask_arr, rot_mask_arr,
                          rotation_mirror):
        """Create a JIT-compiled solver for given parameters."""

        # Convert masks to backend arrays
        pos_mask = backend.array(pos_mask_arr)
        rot_mask = backend.array(rot_mask_arr)

        # Check mask sums for determining constraint types
        pos_mask_sum = np.sum(pos_mask_arr)
        rot_mask_sum = np.sum(rot_mask_arr)
        has_pos_constraint = pos_mask_sum > 0
        has_rot_constraint = rot_mask_sum > 0

        # Create 180° rotation matrix for mirror axis
        mirror_rot = _create_mirror_rotation_matrix(rotation_mirror, backend)

        # Use SO(3) log rotation error if JAX backend is available
        use_so3_log = backend.name == 'jax'

        def _compute_rot_err_local_gd(target_r, current_r):
            """Compute rotation error vector in local (current) frame.

            Uses SO(3) logarithmic map when JAX backend is available,
            otherwise falls back to anti-symmetric extraction.
            """
            if use_so3_log:
                # Use SO(3) logarithmic map for better accuracy
                return rotation_error_so3_log(current_r, target_r)
            else:
                # Fallback: anti-symmetric extraction
                r_diff = backend.matmul(backend.transpose(current_r), target_r)
                return 0.5 * backend.stack([
                    r_diff[2, 1] - r_diff[1, 2],
                    r_diff[0, 2] - r_diff[2, 0],
                    r_diff[1, 0] - r_diff[0, 1]
                ])

        def compute_rot_error_single(rot, target_rot):
            """Compute rotation error for a single target rotation."""
            # Compute in local frame and mask there
            rot_err_local = _compute_rot_err_local_gd(target_rot, rot)
            return backend.sum((rot_err_local * rot_mask) ** 2)

        def compute_rot_error_single_for_check(rot, target_rot):
            """Compute rotation error for convergence check."""
            # Compute in local frame and mask there
            rot_err_local = _compute_rot_err_local_gd(target_rot, rot)
            return backend.sqrt(backend.sum((rot_err_local * rot_mask) ** 2))

        def loss_fn(opt_angles, target_pos, target_rot):
            """Compute weighted pose error with mask constraints."""
            # Expand to full angles (including mimic joints)
            full_angles = _expand_to_full_angles(opt_angles)
            pos, rot = forward_kinematics_ee(backend, full_angles, fk_params)

            # Position error with mask
            pos_diff = pos - target_pos
            pos_err = backend.sum((pos_diff * pos_mask) ** 2)

            # Rotation error with mask (and optional mirror)
            if mirror_rot is not None:
                # Compute error for both normal and mirrored target
                rot_err_normal = compute_rot_error_single(rot, target_rot)
                target_rot_mirrored = backend.matmul(target_rot, mirror_rot)
                rot_err_mirror = compute_rot_error_single(rot, target_rot_mirrored)
                # Take minimum
                rot_err = backend.minimum(rot_err_normal, rot_err_mirror)
            else:
                rot_err = compute_rot_error_single(rot, target_rot)

            return pos_weight * pos_err + rot_weight * rot_err

        loss_and_grad = backend.value_and_grad(loss_fn)

        def compute_errors(opt_angles, target_pos, target_rot):
            """Compute position and rotation errors."""
            full_angles = _expand_to_full_angles(opt_angles)
            pos, rot = forward_kinematics_ee(backend, full_angles, fk_params)

            # Position error
            pos_diff = pos - target_pos
            pos_err = backend.sqrt(backend.sum((pos_diff * pos_mask) ** 2))

            # Rotation error (with optional mirror)
            if mirror_rot is not None:
                rot_err_normal = compute_rot_error_single_for_check(rot, target_rot)
                target_rot_mirrored = backend.matmul(target_rot, mirror_rot)
                rot_err_mirror = compute_rot_error_single_for_check(rot, target_rot_mirrored)
                rot_err = backend.minimum(rot_err_normal, rot_err_mirror)
            else:
                rot_err = compute_rot_error_single_for_check(rot, target_rot)

            return pos_err, rot_err

        def check_converged(pos_err, rot_err):
            """Check if converged based on mask constraints."""
            if has_pos_constraint and has_rot_constraint:
                return (pos_err < pos_threshold) & (rot_err < rot_threshold)
            elif has_pos_constraint:
                return pos_err < pos_threshold
            elif has_rot_constraint:
                return rot_err < rot_threshold
            else:
                return backend.array(True)

        def solve_single(init_opt_angles, target_pos, target_rot):
            """Solve IK for a single target with early stopping."""

            def cond_fn(state):
                """Continue if not converged and not at max iterations."""
                opt_angles, iteration, pos_err, rot_err = state
                not_converged = ~check_converged(pos_err, rot_err)
                not_max_iter = iteration < max_iterations
                return not_converged & not_max_iter

            def body_fn(state):
                """Single iteration step."""
                opt_angles, iteration, _, _ = state

                # Compute gradient and update
                loss, grad = loss_and_grad(opt_angles, target_pos, target_rot)
                new_opt_angles = opt_angles - learning_rate * grad
                new_opt_angles = backend.clip(
                    new_opt_angles, joint_limits_lower, joint_limits_upper
                )

                # Compute errors for convergence check
                pos_err, rot_err = compute_errors(new_opt_angles, target_pos, target_rot)

                return (new_opt_angles, iteration + 1, pos_err, rot_err)

            # Initial state: (angles, iteration=0, pos_err=inf, rot_err=inf)
            init_pos_err, init_rot_err = compute_errors(
                init_opt_angles, target_pos, target_rot
            )
            init_state = (init_opt_angles, 0, init_pos_err, init_rot_err)

            # Run optimization with early stopping
            final_opt_angles, final_iter, final_pos_err, final_rot_err = backend.while_loop(
                cond_fn, body_fn, init_state
            )

            # Expand to full angles
            final_full_angles = _expand_to_full_angles(final_opt_angles)

            # Check success
            success = check_converged(final_pos_err, final_rot_err)

            # Combined error for best solution selection
            combined_err = final_pos_err + final_rot_err

            return final_full_angles, success, combined_err

        # Vectorize over batch dimension (only batched args now)
        batched_solve = backend.vmap(solve_single)

        def solve_batch(init_opt_angles, target_positions, target_rotations):
            return batched_solve(init_opt_angles, target_positions, target_rotations)

        # JIT compile if supported
        return backend.compile(solve_batch)

    def solve(target_positions, target_rotations,
              initial_angles=None,
              max_iterations=100,
              learning_rate=0.1,
              pos_weight=1.0,
              rot_weight=0.1,
              pos_threshold=0.001,
              rot_threshold=0.1,
              position_mask=True,
              rotation_mask=True,
              rotation_mirror=None,
              attempts_per_pose=1,
              use_current_angles=True,
              select_closest_to_initial=False):
        """Solve batch IK.

        Parameters
        ----------
        target_positions : array-like
            Target positions (N, 3).
        target_rotations : array-like
            Target rotation matrices (N, 3, 3).
        initial_angles : array-like, optional
            Initial joint angles (N, n_joints) or (n_joints,).
            If attempts_per_pose > 1 and use_current_angles=True, this is used
            as the first attempt for each target.
        max_iterations : int
            Maximum gradient descent iterations.
        learning_rate : float
            Gradient descent step size.
        pos_weight : float
            Position error weight.
        rot_weight : float
            Rotation error weight.
        pos_threshold : float
            Position error threshold for success (in meters).
        rot_threshold : float
            Rotation error threshold for success.
            For single-axis constraint: 0 = aligned, 1 = perpendicular.
            For multi-axis constraint: Frobenius norm of rotation matrix diff.
            Default is 0.1.
        position_mask : bool, str, list, or numpy.ndarray
            Position constraint mask. Specifies which position axes to constrain.
            - True: constrain all axes (default)
            - False: no position constraint
            - 'x', 'y', 'z': constrain single axis
            - 'xy', 'xz', 'yz': constrain two axes
            - [1, 1, 0]: array form (1=constrain, 0=free)
        rotation_mask : bool, str, list, or numpy.ndarray
            Rotation constraint mask. Specifies which rotation axes to constrain.
            - True: constrain all rotation axes (default)
            - False: no rotation constraint
            - 'x', 'y', 'z': constrain single axis direction
            - 'xy', 'xz', 'yz': constrain two axis directions
            - [1, 1, 0]: array form (1=constrain, 0=free)
        rotation_mirror : str or None
            Allow 180° rotated orientation around specified axis.
            - None: no mirror (default)
            - 'x': allow 180° rotation around x-axis
            - 'y': allow 180° rotation around y-axis
            - 'z': allow 180° rotation around z-axis
            Useful when gripper orientation can be flipped (e.g., up or down).
        attempts_per_pose : int
            Number of IK attempts per target pose. Each attempt uses a different
            initial configuration. The best solution (lowest error) is returned.
            Default is 1 (single attempt).
        use_current_angles : bool
            If True and attempts_per_pose > 1, use initial_angles as the first
            attempt (like viser's strategy). Remaining attempts use random
            initial values. Default is True.

        Returns
        -------
        tuple
            (solutions, success_flags, combined_errors)
            combined_errors is the sum of position and rotation errors.
        """
        target_positions = backend.array(np.asarray(target_positions, dtype=np.float64))
        target_rotations = backend.array(np.asarray(target_rotations, dtype=np.float64))
        n_targets = target_positions.shape[0]
        n_opt_joints = len(non_mimic_indices)

        # Handle initial angles
        if initial_angles is None:
            # Use middle of joint limits as initial guess (for non-mimic joints only)
            init = (joint_limits_lower + joint_limits_upper) / 2
            base_initial_opt_angles = backend.stack([init] * n_targets)
        else:
            initial_angles = backend.array(np.asarray(initial_angles, dtype=np.float64))
            if len(initial_angles.shape) == 1:
                initial_angles = backend.stack([initial_angles] * n_targets)
            # Extract non-mimic joint angles
            base_initial_opt_angles = initial_angles[:, non_mimic_indices]

        # Generate multiple initial values if attempts_per_pose > 1
        if attempts_per_pose > 1:
            # Convert to numpy for expansion
            target_positions_np = backend.to_numpy(target_positions)
            target_rotations_np = backend.to_numpy(target_rotations)

            # Expand targets to (n_targets * attempts_per_pose)
            # Each target is repeated attempts_per_pose times
            expanded_target_positions_np = np.repeat(
                target_positions_np, attempts_per_pose, axis=0
            )
            expanded_target_rotations_np = np.repeat(
                target_rotations_np, attempts_per_pose, axis=0
            )

            # Generate initial angles for all attempts (vectorized)
            # Convert joint limits to numpy for random generation
            lower_np = backend.to_numpy(joint_limits_lower)
            upper_np = backend.to_numpy(joint_limits_upper)
            base_initial_opt_angles_np = backend.to_numpy(base_initial_opt_angles)

            n_expanded = n_targets * attempts_per_pose

            if use_current_angles:
                # First attempt uses provided angles, rest are random
                # Shape: (n_targets, attempts_per_pose, n_opt_joints)
                all_initial_opt_angles = np.random.uniform(
                    lower_np, upper_np,
                    size=(n_targets, attempts_per_pose, n_opt_joints)
                )
                # Set first attempt to provided initial angles
                all_initial_opt_angles[:, 0, :] = base_initial_opt_angles_np
                # Reshape to (n_expanded, n_opt_joints)
                all_initial_opt_angles = all_initial_opt_angles.reshape(
                    n_expanded, n_opt_joints
                )
            else:
                # All attempts are random
                all_initial_opt_angles = np.random.uniform(
                    lower_np, upper_np, size=(n_expanded, n_opt_joints)
                )

            initial_opt_angles = backend.array(
                all_initial_opt_angles.astype(np.float64))
            target_positions_for_solve = backend.array(
                expanded_target_positions_np.astype(np.float64))
            target_rotations_for_solve = backend.array(
                expanded_target_rotations_np.astype(np.float64))
        else:
            initial_opt_angles = base_initial_opt_angles
            target_positions_for_solve = target_positions
            target_rotations_for_solve = target_rotations

        # Normalize masks to arrays
        pos_mask_arr = normalize_axis_mask(position_mask)
        rot_mask_arr = normalize_axis_mask(rotation_mask)

        # Get or create JIT-compiled solver for these parameters
        # Include masks, thresholds, and mirror in cache key
        cache_key = (max_iterations, learning_rate, pos_weight, rot_weight,
                     pos_threshold, rot_threshold,
                     tuple(pos_mask_arr), tuple(rot_mask_arr), rotation_mirror)
        if cache_key not in _jit_cache:
            _jit_cache[cache_key] = _create_solver_fn(
                max_iterations, learning_rate, pos_weight, rot_weight,
                pos_threshold, rot_threshold, pos_mask_arr, rot_mask_arr,
                rotation_mirror
            )

        solver_fn = _jit_cache[cache_key]

        # Solve all (targets × attempts)
        all_solutions, all_success, all_errors = solver_fn(
            initial_opt_angles, target_positions_for_solve, target_rotations_for_solve
        )

        # If multiple attempts, select best solution for each target
        if attempts_per_pose > 1:
            # Convert to numpy for selection
            all_solutions_np = backend.to_numpy(all_solutions)
            all_success_np = backend.to_numpy(all_success)
            all_errors_np = backend.to_numpy(all_errors)

            solutions, success_flags, errors = _select_best_attempts(
                all_solutions_np, all_success_np, all_errors_np,
                n_targets, attempts_per_pose, n_joints,
                select_closest_to_initial, initial_angles)

            return (backend.array(solutions), backend.array(success_flags),
                    backend.array(errors))
        else:
            return all_solutions, all_success, all_errors

    # Create FK function for external use
    def fk_fn(angles):
        return forward_kinematics_ee(backend, angles, fk_params)

    # Attach parameters for reference
    solve.n_joints = n_joints
    solve.joint_limits_lower = fk_params['joint_limits_lower']
    solve.joint_limits_upper = fk_params['joint_limits_upper']
    solve.fk_fn = fk_fn
    solve.fk_params = fk_params
    solve.backend = backend
    solve.method = 'gradient_descent'

    return solve


def _axis_angle_to_matrix_batched(axis, angles):
    """Convert axis-angle to rotation matrices for a batch of angles.

    Uses Rodrigues' formula with NumPy broadcasting for efficiency.

    Parameters
    ----------
    axis : numpy.ndarray
        Rotation axis (3,).
    angles : numpy.ndarray
        Rotation angles (batch,).

    Returns
    -------
    rotations : numpy.ndarray
        Rotation matrices (batch, 3, 3).
    """
    # Normalize axis
    axis = axis / (np.linalg.norm(axis) + 1e-10)

    # Skew-symmetric matrix K
    K = skew_symmetric_matrix(axis)

    # K @ K precomputed
    K2 = K @ K

    # Rodrigues formula: R = I + sin(θ)K + (1-cos(θ))K²
    # angles: (batch,)
    c = np.cos(angles)[:, None, None]  # (batch, 1, 1)
    s = np.sin(angles)[:, None, None]  # (batch, 1, 1)

    I = np.eye(3)
    return I + s * K + (1 - c) * K2  # (batch, 3, 3)


def compute_geometric_jacobian_batched_numpy(
        joint_angles_batch, fk_params, non_mimic_indices=None,
        mimic_parent_indices=None, mimic_multipliers=None):
    """Compute the geometric Jacobian for a batch of joint angles using NumPy.

    Computes the 6xN_opt Jacobian matrix (with mimic joint folding) for each
    element in the batch, along with the end-effector pose.

    Parameters
    ----------
    joint_angles_batch : numpy.ndarray
        Joint angles (batch, n_joints).
    fk_params : dict
        FK parameters from extract_fk_parameters().
    non_mimic_indices : numpy.ndarray, optional
        Indices of non-mimic joints. Computed from fk_params if None.
    mimic_parent_indices : numpy.ndarray, optional
        Mimic parent indices. Computed from fk_params if None.
    mimic_multipliers : numpy.ndarray, optional
        Mimic multipliers. Computed from fk_params if None.

    Returns
    -------
    J_opt : numpy.ndarray
        Geometric Jacobian (batch, 6, n_opt).
    ee_pos : numpy.ndarray
        End-effector positions (batch, 3).
    ee_rot : numpy.ndarray
        End-effector rotations (batch, 3, 3).
    """
    batch_size = joint_angles_batch.shape[0]
    n_joints = fk_params['n_joints']

    translations = fk_params['link_translations']
    local_rotations = fk_params['link_rotations']
    axes = fk_params['joint_axes']
    base_pos = fk_params['base_position']
    base_rot = fk_params['base_rotation']
    ref_angles = fk_params['ref_angles']
    joint_types = fk_params['joint_types']
    ee_offset_pos = fk_params['ee_offset_position']
    ee_offset_rot = fk_params['ee_offset_rotation']

    # Get mimic joint info
    if non_mimic_indices is None or mimic_parent_indices is None:
        _mimic_parent = fk_params.get(
            'mimic_parent_indices', np.array([-1] * n_joints, dtype=np.int32))
        _mimic_mult = fk_params.get('mimic_multipliers', np.ones(n_joints))
        _non_mimic = np.array(
            [i for i in range(n_joints) if _mimic_parent[i] < 0],
            dtype=np.int32)
        if non_mimic_indices is None:
            non_mimic_indices = _non_mimic
        if mimic_parent_indices is None:
            mimic_parent_indices = _mimic_parent
        if mimic_multipliers is None:
            mimic_multipliers = _mimic_mult
    n_opt = len(non_mimic_indices)

    # Handle mimic joints in angles
    _fk_mimic_parent = fk_params.get('mimic_parent_indices')
    if _fk_mimic_parent is not None:
        _fk_mimic_mult = fk_params['mimic_multipliers']
        _fk_mimic_off = fk_params['mimic_offsets']
        effective_angles = joint_angles_batch.copy()
        for i in range(n_joints):
            parent_idx = _fk_mimic_parent[i]
            if parent_idx >= 0:
                effective_angles[:, i] = (
                    joint_angles_batch[:, parent_idx] * _fk_mimic_mult[i]
                    + _fk_mimic_off[i]
                )
        joint_angles_batch = effective_angles

    # Forward kinematics, tracking joint positions and axes in world frame
    current_pos = np.tile(base_pos, (batch_size, 1))
    current_rot = np.tile(base_rot, (batch_size, 1, 1))

    # Store joint positions and world-frame axes for Jacobian computation
    joint_positions = np.zeros((n_joints, batch_size, 3))
    joint_axes_world = np.zeros((n_joints, batch_size, 3))

    for i in range(n_joints):
        # Apply link static transform
        current_pos = current_pos + current_rot @ translations[i]
        current_rot = current_rot @ local_rotations[i]

        # Store joint position and axis in world frame
        joint_positions[i] = current_pos.copy()
        joint_axes_world[i] = current_rot @ axes[i]

        # Apply joint motion
        delta_angles = joint_angles_batch[:, i] - ref_angles[i]

        if joint_types[i] == 'prismatic':
            current_pos = current_pos + (current_rot @ axes[i]) * delta_angles[:, None]
        else:
            joint_rots = _axis_angle_to_matrix_batched(axes[i], delta_angles)
            current_rot = current_rot @ joint_rots

    # Apply end-effector offset
    ee_pos = current_pos + current_rot @ ee_offset_pos
    ee_rot = current_rot @ ee_offset_rot

    # Compute full Jacobian columns: (batch, 6, n_joints)
    J_full = np.zeros((batch_size, 6, n_joints))

    for i in range(n_joints):
        z_i = joint_axes_world[i]  # (batch, 3)
        p_i = joint_positions[i]    # (batch, 3)

        if joint_types[i] in ('revolute', 'continuous'):
            # J_v = z × (p_ee - p_i)
            r = ee_pos - p_i  # (batch, 3)
            j_v = np.cross(z_i, r)  # (batch, 3)
            j_w = z_i               # (batch, 3)
        else:
            j_v = z_i
            j_w = np.zeros_like(z_i)

        J_full[:, :3, i] = j_v
        J_full[:, 3:, i] = j_w

    # Fold mimic joint contributions into parent joints
    # Build mapping from full joint index to non-mimic index
    full_to_opt = {}
    for opt_idx, full_idx in enumerate(non_mimic_indices):
        full_to_opt[int(full_idx)] = opt_idx

    J_opt = np.zeros((batch_size, 6, n_opt))
    for i in range(n_joints):
        parent_idx = int(mimic_parent_indices[i])
        if parent_idx < 0:
            opt_idx = full_to_opt[i]
            J_opt[:, :, opt_idx] += J_full[:, :, i]
        else:
            if parent_idx in full_to_opt:
                opt_idx = full_to_opt[parent_idx]
                J_opt[:, :, opt_idx] += mimic_multipliers[i] * J_full[:, :, i]

    return J_opt, ee_pos, ee_rot


def forward_kinematics_ee_batched_numpy(joint_angles_batch, fk_params):
    """Compute end-effector pose for a batch of joint angles using NumPy.

    Optimized version that processes all batch elements simultaneously.

    Parameters
    ----------
    joint_angles_batch : numpy.ndarray
        Joint angles (batch, n_joints).
    fk_params : dict
        FK parameters from extract_fk_parameters().

    Returns
    -------
    positions : numpy.ndarray
        End-effector positions (batch, 3).
    rotations : numpy.ndarray
        End-effector rotations (batch, 3, 3).
    """
    batch_size = joint_angles_batch.shape[0]
    n_joints = fk_params['n_joints']

    translations = fk_params['link_translations']  # (n_joints, 3)
    local_rotations = fk_params['link_rotations']  # (n_joints, 3, 3)
    axes = fk_params['joint_axes']  # (n_joints, 3)
    base_pos = fk_params['base_position']  # (3,)
    base_rot = fk_params['base_rotation']  # (3, 3)
    ref_angles = fk_params['ref_angles']  # (n_joints,)
    joint_types = fk_params['joint_types']
    ee_offset_pos = fk_params['ee_offset_position']  # (3,)
    ee_offset_rot = fk_params['ee_offset_rotation']  # (3, 3)

    # Handle mimic joints
    mimic_parent_indices = fk_params.get('mimic_parent_indices')
    if mimic_parent_indices is not None:
        mimic_multipliers = fk_params['mimic_multipliers']
        mimic_offsets = fk_params['mimic_offsets']

        effective_angles = joint_angles_batch.copy()
        for i in range(n_joints):
            parent_idx = mimic_parent_indices[i]
            if parent_idx >= 0:
                effective_angles[:, i] = (
                    joint_angles_batch[:, parent_idx] * mimic_multipliers[i]
                    + mimic_offsets[i]
                )
        joint_angles_batch = effective_angles

    # Initialize batch transforms
    current_pos = np.tile(base_pos, (batch_size, 1))  # (batch, 3)
    current_rot = np.tile(base_rot, (batch_size, 1, 1))  # (batch, 3, 3)

    for i in range(n_joints):
        # Apply link static transform
        # pos = pos + rot @ translation
        current_pos = current_pos + current_rot @ translations[i]
        # rot = rot @ local_rotation
        current_rot = current_rot @ local_rotations[i]

        # Apply joint motion
        delta_angles = joint_angles_batch[:, i] - ref_angles[i]  # (batch,)

        if joint_types[i] == 'prismatic':
            # Translate along axis
            current_pos = current_pos + (current_rot @ axes[i]) * delta_angles[:, None]
        else:
            # Revolute: rotate around axis
            joint_rots = _axis_angle_to_matrix_batched(
                axes[i], delta_angles
            )  # (batch, 3, 3)
            current_rot = current_rot @ joint_rots

    # Apply end-effector offset
    current_pos = current_pos + current_rot @ ee_offset_pos
    current_rot = current_rot @ ee_offset_rot

    return current_pos, current_rot


def _compute_gradient_batched_numpy(loss_fn_batched, angles_batch, eps=1e-7):
    """Compute gradients for a batch of angles using vectorized finite differences.

    Parameters
    ----------
    loss_fn_batched : callable
        Loss function that takes (batch, n_joints) and returns (batch,).
    angles_batch : numpy.ndarray
        Joint angles (batch, n_joints).
    eps : float
        Finite difference step size.

    Returns
    -------
    gradients : numpy.ndarray
        Gradients (batch, n_joints).
    """
    batch_size, n_joints = angles_batch.shape

    # Create perturbed angles for all parameters at once
    # Shape: (batch, n_joints, 2) - plus and minus perturbations
    angles_plus = np.tile(angles_batch[:, :, None], (1, 1, n_joints))  # (batch, n_joints, n_joints)
    angles_minus = angles_plus.copy()

    # Add perturbations along diagonal (perturbing each joint independently)
    for j in range(n_joints):
        angles_plus[:, j, j] += eps
        angles_minus[:, j, j] -= eps

    # Reshape for batch evaluation: (batch * n_joints, n_joints)
    angles_plus_flat = angles_plus.reshape(-1, n_joints)
    angles_minus_flat = angles_minus.reshape(-1, n_joints)

    # Evaluate loss for all perturbed inputs
    loss_plus = loss_fn_batched(angles_plus_flat).reshape(batch_size, n_joints)
    loss_minus = loss_fn_batched(angles_minus_flat).reshape(batch_size, n_joints)

    # Central difference
    gradients = (loss_plus - loss_minus) / (2 * eps)

    return gradients


def create_jax_fk_function(fk_params):
    """Create a pure JAX FK function from extracted parameters.

    This function is provided for backward compatibility with code that
    uses JAX-specific FK functions. For new code, prefer using
    forward_kinematics_ee with get_backend('jax') instead.

    The returned function is fully compatible with JAX transformations
    (jit, vmap, grad) for high-performance batch IK solving.

    Parameters
    ----------
    fk_params : dict
        FK parameters from extract_fk_parameters.

    Returns
    -------
    callable
        Pure JAX FK function: fk_fn(angles) -> (pos, rot)
        - angles: Joint angles (n_joints,)
        - pos: End effector position (3,)
        - rot: End effector rotation matrix (3, 3)

    Examples
    --------
    >>> from skrobot.kinematics.differentiable import (
    ...     extract_fk_parameters, create_jax_fk_function
    ... )
    >>> fk_params = extract_fk_parameters(robot, link_list, move_target)
    >>> fk_fn = create_jax_fk_function(fk_params)
    >>> pos, rot = fk_fn(joint_angles)
    """
    try:
        import jax.numpy as jnp
    except ImportError:
        raise ImportError(
            "JAX is required for create_jax_fk_function. "
            "Install it with: pip install jax jaxlib"
        )

    # Convert parameters to JAX arrays
    link_translations = jnp.array(fk_params['link_translations'])
    link_rotations = jnp.array(fk_params['link_rotations'])
    joint_axes = jnp.array(fk_params['joint_axes'])
    base_position = jnp.array(fk_params['base_position'])
    base_rotation = jnp.array(fk_params['base_rotation'])
    ref_angles = jnp.array(fk_params['ref_angles'])
    ee_offset_position = jnp.array(fk_params['ee_offset_position'])
    ee_offset_rotation = jnp.array(fk_params['ee_offset_rotation'])
    n_joints = fk_params['n_joints']

    def rotation_matrix_axis_angle(axis, theta):
        """Compute rotation matrix from axis-angle (Rodrigues formula)."""
        # Normalize axis
        axis = axis / jnp.sqrt(jnp.dot(axis, axis) + 1e-10)

        # Skew-symmetric matrix
        K = jnp.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])

        # Rodrigues formula: R = I + sin(theta)*K + (1-cos(theta))*K^2
        I = jnp.eye(3)
        return I + jnp.sin(theta) * K + (1 - jnp.cos(theta)) * (K @ K)

    def fk_fn(angles):
        """Pure JAX forward kinematics.

        Parameters
        ----------
        angles : jax.numpy.ndarray
            Joint angles (n_joints,).

        Returns
        -------
        tuple
            (position, rotation) - End effector pose
        """
        # Start from base
        current_pos = base_position
        current_rot = base_rotation

        # Chain through each joint
        for i in range(n_joints):
            # Static link transform
            link_trans = link_translations[i]
            link_rot = link_rotations[i]

            # Apply link static transform
            current_pos = current_pos + current_rot @ link_trans
            current_rot = current_rot @ link_rot

            # Joint rotation as delta from reference angle
            delta_angle = angles[i] - ref_angles[i]
            joint_rot = rotation_matrix_axis_angle(joint_axes[i], delta_angle)
            current_rot = current_rot @ joint_rot

        # Apply end effector offset
        current_pos = current_pos + current_rot @ ee_offset_position
        current_rot = current_rot @ ee_offset_rotation

        return current_pos, current_rot

    return fk_fn


def compute_manipulability(backend, joint_angles, fk_params, position_only: bool = True):
    """Compute Yoshikawa manipulability measure.

    Parameters
    ----------
    backend : object
        Backend to use for computation.
    joint_angles : array
        Joint angles (n_joints,).
    fk_params : dict
        FK parameters from extract_fk_parameters().
    position_only : bool
        If True, compute manipulability for position only.

    Returns
    -------
    manipulability : float
        Manipulability measure (sqrt of det(J @ J.T)).
    """
    if position_only:
        J = compute_jacobian(backend, joint_angles, fk_params)
    else:
        J = compute_full_jacobian(backend, joint_angles, fk_params)

    JJT = backend.matmul(J, backend.transpose(J))
    det = backend.det(JJT)
    return backend.sqrt(backend.maximum(det, backend.array(0.0)))


def solve_ik_scipy(
    robot_model,
    target_coords,
    link_list,
    move_target,
    rotation_mask=True,
    position_mask=True,
    max_iterations=100,
    pos_threshold=0.001,
    rot_threshold=0.017,
):
    """Solve IK using scipy optimization.

    This is a NumPy/SciPy-based IK solver that works without JAX.
    For batch IK solving with autodiff, use create_batch_ik_solver instead.

    Parameters
    ----------
    robot_model : RobotModel
        Robot model.
    target_coords : Coordinates
        Target pose.
    link_list : list
        List of links in the kinematic chain.
    move_target : CascadedCoords
        End effector coordinates.
    rotation_mask : bool
        Whether to constrain rotation.
    position_mask : bool
        Whether to constrain translation.
    max_iterations : int
        Maximum iterations.
    pos_threshold : float
        Position threshold.
    rot_threshold : float
        Rotation threshold in radians.

    Returns
    -------
    numpy.ndarray or False
        Joint angles if successful, False otherwise.
    """
    from scipy.optimize import minimize

    # Get joint limits
    lower_bounds = []
    upper_bounds = []
    for link in link_list:
        joint = link.joint
        if hasattr(joint, 'min_angle') and joint.min_angle is not None:
            lower_bounds.append(joint.min_angle)
        else:
            lower_bounds.append(-np.pi)
        if hasattr(joint, 'max_angle') and joint.max_angle is not None:
            upper_bounds.append(joint.max_angle)
        else:
            upper_bounds.append(np.pi)

    bounds = list(zip(lower_bounds, upper_bounds))

    # Get target pose
    target_pos = target_coords.worldpos()
    target_rot = target_coords.worldrot()

    # Save current angles
    original_angles = np.array([link.joint.joint_angle() for link in link_list])

    def objective(angles):
        """Compute pose error."""
        # Set joint angles
        for i, link in enumerate(link_list):
            link.joint.joint_angle(angles[i])

        # Get current pose
        current_pos = move_target.worldpos()
        current_rot = move_target.worldrot()

        # Position error
        pos_err = np.sum((current_pos - target_pos) ** 2)

        # Rotation error
        if rotation_mask:
            rot_err = np.sum((current_rot - target_rot) ** 2)
        else:
            rot_err = 0.0

        return pos_err + 0.1 * rot_err

    # Optimize
    result = minimize(
        objective,
        original_angles,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': max_iterations}
    )

    # Check if converged
    for i, link in enumerate(link_list):
        link.joint.joint_angle(result.x[i])

    final_pos = move_target.worldpos()

    pos_err = np.linalg.norm(final_pos - target_pos)

    # Restore original angles
    for i, link in enumerate(link_list):
        link.joint.joint_angle(original_angles[i])

    if pos_err < pos_threshold:
        return result.x
    else:
        return False


def filter_targets_by_reachability(
    target_positions,
    reachability_map,
    return_mask=False,
):
    """Filter target positions by reachability.

    This is a utility function that can be used with any IK solver
    to pre-filter unreachable targets.

    Parameters
    ----------
    target_positions : np.ndarray
        Target positions with shape (N, 3) or (N, 6/7) where first 3
        columns are position.
    reachability_map : ReachabilityMap
        Computed reachability map.
    return_mask : bool
        If True, also return the boolean mask.

    Returns
    -------
    np.ndarray
        Filtered target positions (M, ...) where M <= N.
    np.ndarray (optional)
        Boolean mask of shape (N,) if return_mask=True.

    Examples
    --------
    >>> # Filter targets before batch IK
    >>> filtered, mask = filter_targets_by_reachability(
    ...     targets, rmap, return_mask=True
    ... )
    >>> solutions = batch_ik_solve(filtered)
    >>> # Reconstruct full results
    >>> full_solutions = np.full((len(targets), n_joints), np.nan)
    >>> full_solutions[mask] = solutions
    """
    target_positions = np.asarray(target_positions)
    positions = target_positions[:, :3]

    scores = reachability_map.get_reachability_at_positions(positions)
    mask = scores > 0

    if return_mask:
        return target_positions[mask], mask
    return target_positions[mask]


def create_reachability_aware_solver(
    robot_model,
    link_list,
    move_target,
    reachability_map,
    backend_name='jax',
):
    """Create a batch IK solver with built-in reachability filtering.

    This wraps create_batch_ik_solver with automatic reachability
    pre-filtering for efficiency.

    Parameters
    ----------
    robot_model : RobotModel
        Robot model.
    link_list : list
        List of links in the kinematic chain.
    move_target : CascadedCoords
        End effector coordinates.
    reachability_map : ReachabilityMap
        Pre-computed reachability map.
    backend_name : str
        Backend to use. Default is 'jax'.

    Returns
    -------
    callable
        Batch IK solver with signature:
        solve(target_positions, target_rotations, filter_unreachable=True, ...)
        -> (solutions, success, errors, original_indices)

    Examples
    --------
    >>> solver = create_reachability_aware_solver(
    ...     robot, link_list, move_target, rmap
    ... )
    >>> solutions, success, errors, indices = solver(
    ...     positions, rotations, filter_unreachable=True
    ... )
    >>> # indices maps back to original target array
    """
    base_solver = create_batch_ik_solver(
        robot_model, link_list, move_target, backend_name
    )

    def solve_with_reachability(
        target_positions,
        target_rotations,
        filter_unreachable=True,
        **kwargs
    ):
        """Solve batch IK with optional reachability filtering.

        Parameters
        ----------
        target_positions : array-like
            Target positions (N, 3).
        target_rotations : array-like
            Target rotations (N, 3, 3).
        filter_unreachable : bool
            If True, skip unreachable targets. Default is True.
        **kwargs
            Additional arguments passed to the base solver.

        Returns
        -------
        tuple
            (solutions, success_flags, errors, original_indices)
            where original_indices maps results back to input array.
        """
        target_positions = np.asarray(target_positions)
        target_rotations = np.asarray(target_rotations)
        n_targets = len(target_positions)
        original_indices = np.arange(n_targets)

        if filter_unreachable:
            scores = reachability_map.get_reachability_at_positions(
                target_positions
            )
            reachable_mask = scores > 0

            if not np.all(reachable_mask):
                target_positions = target_positions[reachable_mask]
                target_rotations = target_rotations[reachable_mask]
                original_indices = original_indices[reachable_mask]

                if len(target_positions) == 0:
                    # All unreachable
                    backend = base_solver.backend
                    empty = backend.array([]).reshape(0, base_solver.n_joints)
                    return empty, np.array([]), np.array([]), original_indices

        solutions, success, errors = base_solver(
            target_positions, target_rotations, **kwargs
        )

        return solutions, success, errors, original_indices

    # Attach properties from base solver
    solve_with_reachability.n_joints = base_solver.n_joints
    solve_with_reachability.joint_limits_lower = base_solver.joint_limits_lower
    solve_with_reachability.joint_limits_upper = base_solver.joint_limits_upper
    solve_with_reachability.fk_fn = base_solver.fk_fn
    solve_with_reachability.fk_params = base_solver.fk_params
    solve_with_reachability.backend = base_solver.backend
    solve_with_reachability.reachability_map = reachability_map

    return solve_with_reachability

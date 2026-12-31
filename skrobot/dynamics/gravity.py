"""Gravity torque computation for robotics.

This module provides functions to compute gravity-induced torques
on robot joints. The gravity torque is the gradient of gravitational
potential energy with respect to joint angles:

    tau = grad(U(q))

where U(q) = sum_i(m_i * g^T * p_i(q)) is the potential energy.

Supports both NumPy and JAX backends for automatic differentiation.
"""

import warnings

import numpy as np

from skrobot.backend import get_backend
from skrobot.backend import rodrigues_rotation as _rodrigues_rotation


def _warn_if_massless(params):
    """Warn when none of the links has mass, so that gravity does nothing.

    Parameters
    ----------
    params : dict
        Parameters from extract_inverse_dynamics_parameters().
    """
    if not params['all_mass_links'] and not np.any(params['link_masses']):
        warnings.warn(
            'None of the links has mass, so gravity and inertia add nothing '
            'to the joint torques. Does the URDF have <inertial> elements?',
            RuntimeWarning, stacklevel=3)


def _is_carried_by(link, ancestor):
    """Whether link is ancestor itself or hangs below it."""
    while link is not None:
        if link is ancestor:
            return True
        link = link.parent
    return False


def compute_gravity_torque(
    robot_model,
    joint_angles=None,
    gravity=None,
    link_list=None
):
    """Compute gravity torque using NumPy.

    Parameters
    ----------
    robot_model : RobotModel
        Robot model with mass properties.
    joint_angles : array-like, optional
        Joint angles. If None, uses current angles.
    gravity : array-like, optional
        Gravity vector in world frame. Default: [0, 0, -9.81]
    link_list : list, optional
        Links whose joints to compute torques for. If None, uses all
        movable joints. Every link a joint carries counts towards its
        torque, whether or not it is in this list.

    Returns
    -------
    torques : np.ndarray, shape (n_joints,)
        Torque [N*m], or force [N] for a prismatic joint, each joint must
        exert to hold the pose against gravity, dU/dq.

    Examples
    --------
    >>> from skrobot.dynamics import compute_gravity_torque
    >>> tau = compute_gravity_torque(robot)
    >>> print(f"Gravity torques: {tau}")
    """
    if gravity is None:
        gravity = np.array([0.0, 0.0, -9.81])
    else:
        gravity = np.asarray(gravity)

    # Determine link list
    if link_list is None:
        link_list = []
        for link in robot_model.link_list:
            if hasattr(link, 'joint') and link.joint is not None:
                if link.joint.is_movable:
                    link_list.append(link)

    n_joints = len(link_list)

    # Store current angles and optionally set new ones
    original_angles = [link.joint.joint_angle() for link in link_list]
    if joint_angles is not None:
        for i, link in enumerate(link_list):
            link.joint.joint_angle(float(joint_angles[i]))

    # Compute torques
    torques = np.zeros(n_joints)

    for i in range(n_joints):
        link_i = link_list[i]
        joint_i = link_i.joint

        # Joint position and axis in world frame
        joint_pos = link_i.worldpos()
        joint_axis = link_i.worldrot() @ np.array(joint_i.axis)

        total_torque = 0.0

        # Sum contributions from all links the joint carries
        for link_j in robot_model.link_list:
            if not _is_carried_by(link_j, link_i):
                continue

            # Get mass and COM
            mass = getattr(link_j, 'mass', 0.0) or 0.0
            if mass <= 0:
                continue

            com_local = getattr(link_j, 'centroid', None)
            if com_local is None:
                com_local = np.zeros(3)
            else:
                com_local = np.asarray(com_local)

            # Gravity force
            F_gravity = mass * gravity

            if joint_i.joint_type == 'prismatic':
                # The joint only feels the force along its axis
                total_torque += np.dot(F_gravity, joint_axis)
                continue

            # COM in world frame
            com_world = link_j.worldrot() @ com_local + link_j.worldpos()

            # Moment arm from joint i to COM j
            r = com_world - joint_pos

            # Torque = r x F, projected onto joint axis
            torque_vec = np.cross(r, F_gravity)
            total_torque += np.dot(torque_vec, joint_axis)

        # Gravity's moment about the axis; holding takes the opposite.
        torques[i] = -total_torque

    # Restore original angles
    for i, link in enumerate(link_list):
        link.joint.joint_angle(original_angles[i])

    return torques


def _lump_carried_links(params):
    """Add the links each chain link carries rigidly to its mass and CoM.

    Links outside the chain (fixed joints, joints that are not listed) hang
    on their closest ancestor in the chain, in the pose they have now.

    Parameters
    ----------
    params : dict
        Parameters from extract_inverse_dynamics_parameters().

    Returns
    -------
    masses : np.ndarray, shape (n_joints,)
        Mass moving with each chain link.
    coms : np.ndarray, shape (n_joints, 3)
        Center of that mass in the frame of the chain link.
    """
    masses = np.array(params['link_masses'], dtype=np.float64)
    moments = masses[:, None] * np.asarray(params['link_coms'])
    chain_link_names = params['chain_link_names']

    for k, link in enumerate(params['all_mass_links']):
        if link.name in chain_link_names:
            continue
        carrier = link.parent
        while carrier is not None and carrier.name not in chain_link_names:
            carrier = carrier.parent
        if carrier is None:
            # No joint of the chain moves this link.
            continue
        com_world = (link.worldrot() @ params['all_mass_link_coms'][k]
                     + link.worldpos())
        com = carrier.worldrot().T @ (com_world - carrier.worldpos())
        mass = params['all_mass_link_masses'][k]
        idx = chain_link_names.index(carrier.name)
        masses[idx] += mass
        moments[idx] += mass * com

    coms = np.zeros_like(moments)
    has_mass = masses > 0
    coms[has_mass] = moments[has_mass] / masses[has_mass, None]
    return masses, coms


def _build_link_transforms_function(params, backend):
    """Build the forward kinematics of the links in params.

    Parameters
    ----------
    params : dict
        Parameters from extract_inverse_dynamics_parameters().
    backend : DifferentiableBackend
        Backend to use.

    Returns
    -------
    compute_link_transforms : Callable
        joint_angles -> (positions, rotations), two lists in the order of
        params. joint_angles is in the order of the link_list that params
        were extracted for.
    """
    joint_axes = backend.array(params['joint_axes'])
    link_translations = backend.array(params['link_translations'])
    link_rotations = backend.array(params['link_rotations'])
    base_position = backend.array(params['base_position'])
    base_rotation = backend.array(params['base_rotation'])
    joint_types = params['joint_types']
    ref_angles = params['ref_angles']
    parent_indices = params['parent_indices']
    sorted_to_original = params['sorted_to_original']

    def compute_link_transforms(joint_angles):
        positions = []
        rotations = []
        # Parents come before their children in params.
        for i, parent_idx in enumerate(parent_indices):
            if parent_idx < 0:
                parent_pos, parent_rot = base_position, base_rotation
            else:
                parent_pos = positions[parent_idx]
                parent_rot = rotations[parent_idx]
            pos = parent_pos + parent_rot @ link_translations[i]
            rot = parent_rot @ link_rotations[i]

            # The static transforms were taken at the reference angles.
            delta = joint_angles[sorted_to_original[i]] - ref_angles[i]
            if joint_types[i] == 'prismatic':
                pos = pos + rot @ joint_axes[i] * delta
            else:
                rot = rot @ _rodrigues_rotation(backend, joint_axes[i], delta)
            positions.append(pos)
            rotations.append(rot)
        return positions, rotations

    return compute_link_transforms


def build_gravity_torque_function(params, backend=None):
    """Build gravity torque function with autodiff support.

    Parameters
    ----------
    params : dict
        Parameters from extract_inverse_dynamics_parameters(). Links that
        are not in its link_list count as fixed to the link that carries
        them, in the pose they have when this function is called.
    backend : DifferentiableBackend, optional
        Backend to use. If None, uses JAX if available, else NumPy.

    Returns
    -------
    gravity_torque_fn : Callable
        (joint_angles, gravity) -> torques
        Pure function compatible with backend's autodiff.

    Examples
    --------
    >>> from skrobot.dynamics import build_gravity_torque_function
    >>> from skrobot.dynamics import extract_inverse_dynamics_parameters
    >>> params = extract_inverse_dynamics_parameters(robot)
    >>> gravity_fn = build_gravity_torque_function(params)
    >>> q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    >>> g = np.array([0.0, 0.0, -9.81])
    >>> tau = gravity_fn(q, g)
    """
    if backend is None:
        try:
            backend = get_backend('jax')
        except (ImportError, KeyError):
            backend = get_backend('numpy')

    _warn_if_massless(params)
    masses, coms = _lump_carried_links(params)
    link_masses = backend.array(masses)
    link_coms = backend.array(coms)
    joint_axes = backend.array(params['joint_axes'])
    joint_types = params['joint_types']
    descendant_matrix = params['descendant_matrix']
    original_to_sorted = params['original_to_sorted']
    n_joints = params['n_joints']
    compute_link_transforms = _build_link_transforms_function(params, backend)

    def gravity_torque_fn(joint_angles, gravity=None):
        """Compute gravity torque at each joint.

        Parameters
        ----------
        joint_angles : array, shape (n_joints,)
            Current joint angles.
        gravity : array, shape (3,), optional
            Gravity vector. Default: [0, 0, -9.81]

        Returns
        -------
        torques : array, shape (n_joints,)
            Torque [N*m], or force [N] for a prismatic joint, each joint
            must exert to hold the pose against gravity, dU/dq.
        """
        if gravity is None:
            gravity = backend.array([0.0, 0.0, -9.81])

        positions, rotations = compute_link_transforms(joint_angles)

        torques = []
        for i in range(n_joints):
            joint_axis_world = rotations[i] @ joint_axes[i]

            total_torque = 0.0
            # Only the links below the joint
            for j in np.flatnonzero(descendant_matrix[i]):
                F_gravity = link_masses[j] * gravity
                if joint_types[i] == 'prismatic':
                    load = F_gravity
                else:
                    com_world = rotations[j] @ link_coms[j] + positions[j]
                    load = backend.cross(com_world - positions[i], F_gravity)
                # Gravity's load on the axis; holding takes the opposite.
                total_torque = total_torque - backend.dot(
                    load, joint_axis_world)
            torques.append(total_torque)

        return backend.stack([torques[i] for i in original_to_sorted])

    # Apply JIT if backend supports it
    if backend.supports_jit:
        import jax
        return jax.jit(gravity_torque_fn)
    return gravity_torque_fn


def build_potential_energy_function(params, backend=None):
    """Build potential energy function with autodiff support.

    The gravity torque can be computed as the gradient of potential energy:
        tau = grad(U(q))

    This function returns U(q), which is useful for energy-based analysis.

    Parameters
    ----------
    params : dict
        Parameters from extract_inverse_dynamics_parameters(), used as in
        build_gravity_torque_function(). Links that no joint of its
        link_list moves are left out; they only add a constant.
    backend : DifferentiableBackend, optional
        Backend to use. If None, uses JAX if available, else NumPy.

    Returns
    -------
    potential_energy_fn : Callable
        (joint_angles, gravity) -> scalar energy
        Pure function compatible with backend's autodiff.

    Examples
    --------
    >>> U_fn = build_potential_energy_function(params)
    >>> U = U_fn(q, gravity)
    >>> # Gravity torque via autodiff:
    >>> from skrobot.backend import get_backend
    >>> backend = get_backend('jax')
    >>> tau = backend.gradient(U_fn)(q, gravity)
    """
    if backend is None:
        try:
            backend = get_backend('jax')
        except (ImportError, KeyError):
            backend = get_backend('numpy')

    _warn_if_massless(params)
    masses, coms = _lump_carried_links(params)
    link_masses = backend.array(masses)
    link_coms = backend.array(coms)
    n_joints = params['n_joints']
    compute_link_transforms = _build_link_transforms_function(params, backend)

    def potential_energy_fn(joint_angles, gravity=None):
        """Compute gravitational potential energy.

        U(q) = sum_i(m_i * g^T * p_i(q))

        Parameters
        ----------
        joint_angles : array, shape (n_joints,)
            Joint angles.
        gravity : array, shape (3,), optional
            Gravity vector. Default: [0, 0, -9.81]

        Returns
        -------
        U : float
            Potential energy in Joules.
        """
        if gravity is None:
            gravity = backend.array([0.0, 0.0, -9.81])

        positions, rotations = compute_link_transforms(joint_angles)
        total_energy = 0.0

        for i in range(n_joints):
            # COM in world frame
            com_world = rotations[i] @ link_coms[i] + positions[i]

            # Potential energy contribution: U = -m * g^T * h
            # (negative because gravity points down)
            total_energy = total_energy - link_masses[i] * backend.dot(
                gravity, com_world)

        return total_energy

    # Apply JIT if backend supports it
    if backend.supports_jit:
        import jax
        return jax.jit(potential_energy_fn)
    return potential_energy_fn

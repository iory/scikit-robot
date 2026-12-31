import math
from math import acos
from math import cos
from math import pi
from math import sin
import warnings

import numpy as np


# epsilon for testing whether a number is close to zero
_EPS = np.finfo(float).eps * 4.0
_AXIS_VECTORS = {
    'x': np.array([1, 0, 0]),
    'y': np.array([0, 1, 0]),
    'z': np.array([0, 0, 1]),
    'xyz': np.array([1, 1, 1]),
    '-x': np.array([-1, 0, 0]),
    '-y': np.array([0, -1, 0]),
    '-z': np.array([0, 0, -1]),
    'xy': np.array([1, 1, 0]),
    'yx': np.array([1, 1, 0]),
    'yz': np.array([0, 1, 1]),
    'zy': np.array([0, 1, 1]),
    'zx': np.array([1, 0, 1]),
    'xz': np.array([1, 0, 1]),
}

# Mask vectors: 1 = constrained, 0 = free (opposite of _AXIS_VECTORS usage)
_MASK_VECTORS = {
    'x': np.array([1, 0, 0]),
    'y': np.array([0, 1, 0]),
    'z': np.array([0, 0, 1]),
    'xy': np.array([1, 1, 0]),
    'yx': np.array([1, 1, 0]),
    'yz': np.array([0, 1, 1]),
    'zy': np.array([0, 1, 1]),
    'zx': np.array([1, 0, 1]),
    'xz': np.array([1, 0, 1]),
    'xyz': np.array([1, 1, 1]),
}


def normalize_mask(mask):
    """Normalize mask specification to a 3-element array.

    Mask values indicate which axes to CONSTRAIN.

    Parameters
    ----------
    mask : bool, str, list, or numpy.ndarray
        - True: constrain all axes -> [1, 1, 1]
        - False/None: no constraint -> [0, 0, 0]
        - 'z': constrain z-axis only -> [0, 0, 1]
        - 'xy': constrain x,y axes -> [1, 1, 0]
        - [1, 1, 0]: direct specification

    Returns
    -------
    mask_vector : numpy.ndarray
        3-element array, 1=constrained, 0=free

    Examples
    --------
    >>> from skrobot.coordinates.math import normalize_mask
    >>> normalize_mask(True)
    array([1, 1, 1])
    >>> normalize_mask(False)
    array([0, 0, 0])
    >>> normalize_mask('z')
    array([0, 0, 1])
    >>> normalize_mask('xy')
    array([1, 1, 0])
    >>> normalize_mask([1, 0, 1])
    array([1, 0, 1])
    """
    if mask is None or mask is False:
        return np.array([0, 0, 0])
    if mask is True:
        return np.array([1, 1, 1])
    if isinstance(mask, str):
        if mask in ['xx', 'yy', 'zz']:
            # Double-letter means single axis with emphasis
            axis = mask[0]
            return _MASK_VECTORS[axis].copy()
        if mask in _MASK_VECTORS:
            return _MASK_VECTORS[mask].copy()
        raise ValueError("Unknown mask string: {}".format(mask))
    if isinstance(mask, (list, np.ndarray)):
        arr = np.asarray(mask)
        if arr.shape != (3,):
            raise ValueError("Mask must have 3 elements")
        return arr
    raise ValueError("Invalid mask type: {}".format(type(mask)))


# Alias for normalize_mask (used by differentiable kinematics)
normalize_axis_mask = normalize_mask


def convert_legacy_axis_to_mask(axis):
    """Convert legacy axis specification to new mask format.

    Legacy: axis='x' means IGNORE x-axis (constrain y,z)
    New: mask='x' means CONSTRAIN x-axis only

    Parameters
    ----------
    axis : bool, str, list, or numpy.ndarray
        Legacy axis specification

    Returns
    -------
    mask_vector : numpy.ndarray
        3-element array, 1=constrained, 0=free
    mirror_axis : str or None
        'x', 'y', 'z' if mirror mode was specified, None otherwise

    Examples
    --------
    >>> from skrobot.coordinates.math import convert_legacy_axis_to_mask
    >>> convert_legacy_axis_to_mask(True)
    (array([1, 1, 1]), None)
    >>> convert_legacy_axis_to_mask(False)
    (array([0, 0, 0]), None)
    >>> convert_legacy_axis_to_mask('x')  # ignore x -> constrain y,z
    (array([0, 1, 1]), None)
    >>> convert_legacy_axis_to_mask('xm')  # mirror x
    (array([1, 1, 1]), 'x')
    >>> convert_legacy_axis_to_mask('xx')  # ignore x
    (array([0, 1, 1]), None)
    """
    if axis is None or axis is False:
        return np.array([0, 0, 0]), None
    if axis is True:
        return np.array([1, 1, 1]), None
    if isinstance(axis, str):
        if axis in ['xm', 'ym', 'zm']:
            # Legacy mirror: xm means constrain all with x-mirror
            return np.array([1, 1, 1]), axis[0]  # 'x', 'y', or 'z'
        if axis in ['xx', 'yy', 'zz']:
            # Legacy: 'xx' means ignore x (constrain y,z)
            ignore_idx = {'xx': 0, 'yy': 1, 'zz': 2}[axis]
            mask = np.array([1, 1, 1])
            mask[ignore_idx] = 0
            return mask, None
        if axis == 'xyz':
            # 'xyz' means constrain all axes (like True)
            return np.array([1, 1, 1]), None
        if axis in _AXIS_VECTORS:
            # Legacy: axis indicates which to IGNORE
            # Invert: 1->0, 0->1
            legacy_vec = _AXIS_VECTORS[axis]
            return (1 - legacy_vec).astype(int), None
        raise ValueError("Unknown axis string: {}".format(axis))
    if isinstance(axis, (list, np.ndarray)):
        return np.asarray(axis), None
    raise ValueError("Invalid axis type: {}".format(type(axis)))


def warn_translation_axis_deprecated(stacklevel=2):
    """Emit deprecation warning for translation_axis parameter."""
    warnings.warn(
        "translation_axis is deprecated. Use position_mask instead. "
        "Note: semantics are inverted - position_mask='z' means "
        "constrain z only, while translation_axis='z' meant ignore z.",
        DeprecationWarning, stacklevel=stacklevel + 1)


def warn_rotation_axis_deprecated(stacklevel=2):
    """Emit deprecation warning for rotation_axis parameter."""
    warnings.warn(
        "rotation_axis is deprecated. Use rotation_mask and "
        "rotation_mirror instead. "
        "Note: semantics are inverted - rotation_mask='yz' means "
        "constrain y,z only, while rotation_axis='x' meant ignore x.",
        DeprecationWarning, stacklevel=stacklevel + 1)


def is_mask_array(val):
    """Check if val is a mask array (3-element array or list).

    Parameters
    ----------
    val : any
        Value to check

    Returns
    -------
    bool
        True if val is a 3-element numpy array or list of numbers
    """
    if isinstance(val, np.ndarray):
        return val.ndim == 1 and len(val) == 3
    if isinstance(val, list) and len(val) == 3:
        return all(isinstance(x, (int, float, np.integer, np.floating))
                   for x in val)
    return False


def select_by_mask(vector, mask, mirror_axis=None):
    """Select elements from vector based on mask.

    Parameters
    ----------
    vector : numpy.ndarray
        3-element vector
    mask : numpy.ndarray
        3-element mask array, 1=select, 0=ignore
    mirror_axis : str or None
        If specified ('x', 'y', 'z'), return full vector for mirror mode

    Returns
    -------
    numpy.ndarray
        Selected elements (only where mask == 1)
    """
    if mirror_axis is not None:
        return vector.copy()
    # Dispatch the eight 0/1 mask patterns directly; avoids the
    # ``mask == 1`` intermediate ndarray that ``vector[mask == 1]``
    # allocates.  ``== 1`` preserves the "select exactly where mask
    # equals 1" semantics for any non-0/1 entries.
    m0 = mask[0] == 1
    m1 = mask[1] == 1
    m2 = mask[2] == 1
    if m0:
        if m1:
            if m2:
                return vector.copy()
            return np.array([vector[0], vector[1]])
        if m2:
            return np.array([vector[0], vector[2]])
        return np.array([vector[0]])
    if m1:
        if m2:
            return np.array([vector[1], vector[2]])
        return np.array([vector[1]])
    if m2:
        return np.array([vector[2]])
    return np.array([])


def select_by_axis(vector, axis):
    """Select elements from vector based on legacy axis specification.

    This is for backward compatibility with legacy axis format.

    Parameters
    ----------
    vector : numpy.ndarray
        3-element vector [x, y, z]
    axis : str or bool or None
        Legacy axis specification:
        - False/None: return empty array
        - True: return full vector
        - 'x'/'xx': return [y, z] (ignore x)
        - 'y'/'yy': return [x, z] (ignore y)
        - 'z'/'zz': return [x, y] (ignore z)
        - 'xy'/'yx': return [z] (ignore x,y)
        - 'yz'/'zy': return [x] (ignore y,z)
        - 'zx'/'xz': return [y] (ignore z,x)
        - 'xm'/'ym'/'zm': return full vector (mirror mode)

    Returns
    -------
    numpy.ndarray
        Selected elements based on axis
    """
    if axis in ['x', 'xx']:
        return np.array([vector[1], vector[2]])
    elif axis in ['y', 'yy']:
        return np.array([vector[0], vector[2]])
    elif axis in ['z', 'zz']:
        return np.array([vector[0], vector[1]])
    elif axis in ['xy', 'yx']:
        return np.array([vector[2]])
    elif axis in ['yz', 'zy']:
        return np.array([vector[0]])
    elif axis in ['zx', 'xz']:
        return np.array([vector[1]])
    elif axis is None or axis is False:
        return np.array([])
    elif axis in ['xm', 'ym', 'zm']:
        return vector
    elif axis is True:
        return vector
    else:
        raise ValueError('axis {} is not supported'.format(axis))


def convert_to_axis_vector(axis):
    """Convert axis to float vector.

    Parameters
    ----------
    axis : list or numpy.ndarray or str or bool or None
        rotation axis indicated by number or string.

    Returns
    -------
    axis : numpy.ndarray
        converted axis

    Examples
    --------
    >>> from skrobot.coordinates.math import convert_to_axis_vector
    >>> convert_to_axis_vector('x')
    array([1, 0, 0])
    >>> convert_to_axis_vector('y')
    array([0, 1, 0])
    >>> convert_to_axis_vector('z')
    array([0, 0, 1])
    >>> convert_to_axis_vector('xy')
    array([1, 1, 0])
    >>> convert_to_axis_vector([1, 1, 1])
    array([1, 1, 1])
    >>> convert_to_axis_vector(True)
    array([0, 0, 0])
    >>> convert_to_axis_vector(False)
    array([1, 1, 1])
    """
    if isinstance(axis, str):
        try:
            return _AXIS_VECTORS[axis]
        except KeyError:
            raise NotImplementedError(
                "Axis conversion for '{}' is not implemented.".format(axis))
    elif isinstance(axis, list):
        if len(axis) != 3:
            raise ValueError("Axis list must have exactly three elements.")
        return np.array(axis)
    elif isinstance(axis, np.ndarray):
        if axis.shape != (3,):
            raise ValueError("Axis ndarray must be of shape (3,).")
        return axis
    elif isinstance(axis, bool):
        # If True, returns a zero vector; if False, returns a ones vector
        return np.zeros(3) if axis else np.ones(3)
    elif axis is None:
        return np.ones(3)
    else:
        raise ValueError("Invalid type for axis. "
                         "Must be one of: str, list, ndarray, bool, None.")


def _wrap_axis(axis):
    warnings.warn(
        'Function `_wrap_axis` is deprecated. '
        'Please use `convert_to_axis_vector` instead',
        DeprecationWarning)
    return convert_to_axis_vector(axis)


def to_numpy_array(arr):
    if isinstance(arr, (list, tuple)):
        return np.array(arr)
    elif isinstance(arr, np.ndarray):
        return arr
    else:
        raise TypeError("Input must be a list, tuple, or numpy.ndarray.")


def _check_valid_rotation(rotation):
    """Checks that the given rotation matrix is valid."""
    rotation = np.array(rotation)
    if not isinstance(
            rotation,
            np.ndarray) or not np.issubdtype(
            rotation.dtype,
            np.number):
        raise ValueError('Rotation must be specified as numeric numpy array')

    if len(rotation.shape) != 2 or \
       rotation.shape[0] != 3 or rotation.shape[1] != 3:
        raise ValueError('Rotation must be specified as a 3x3 ndarray')

    if np.abs(np.linalg.det(rotation) - 1.0) > 1e-3:
        raise ValueError('Illegal rotation. Must have determinant == 1.0, '
                         'get {}'.format(np.linalg.det(rotation)))
    return rotation


def _check_valid_translation(translation):
    """Checks that the translation vector is valid."""
    if not isinstance(
            translation,
            np.ndarray) or not np.issubdtype(
            translation.dtype,
            np.number):
        raise ValueError(
            'Translation must be specified as numeric numpy array')

    t = translation.squeeze()
    if len(t.shape) != 1 or t.shape[0] != 3:
        raise ValueError(
            'Translation must be specified as a 3-vector, '
            '3x1 ndarray, or 1x3 ndarray')


def wxyz2xyzw(quat):
    """Convert quaternion [w, x, y, z] to [x, y, z, w] order.

    Parameters
    ----------
    quat : list or numpy.ndarray
        quaternion [w, x, y, z]
    Returns
    -------
    quaternion : numpy.ndarray
        quaternion [x, y, z, w]

    Examples
    --------
    >>> from skrobot.coordinates.math import wxyz2xyzw
    >>> wxyz2xyzw([1, 2, 3, 4])
    array([2, 3, 4, 1])
    """
    if isinstance(quat, (list, tuple)):
        quat = np.array(quat)
    return np.roll(quat, -1, axis=quat.ndim - 1)


def xyzw2wxyz(quat):
    """Convert quaternion [x, y, z, w] to [w, x, y, z] order.

    Parameters
    ----------
    quat : list or numpy.ndarray
        quaternion [x, y, z, w]

    Returns
    -------
    quaternion : numpy.ndarray
        quaternion [w, x, y, z]

    Examples
    --------
    >>> from skrobot.coordinates.math import xyzw2wxyz
    >>> xyzw2wxyz([1, 2, 3, 4])
    array([4, 1, 2, 3])
    """
    if isinstance(quat, (list, tuple)):
        quat = np.array(quat)
    return np.roll(quat, 1, axis=quat.ndim - 1)


def triple_product(a, b, c):
    """Returns Triple Product

    See https://en.wikipedia.org/wiki/Triple_product.

    Geometrically, the scalar triple product

    :math:`a\\cdot(b \\times c)`

    is the (signed) volume of the parallelepiped defined
    by the three vectors given.

    Parameters
    ----------
    a : numpy.ndarray
        vector a
    b : numpy.ndarray
        vector b
    c : numpy.ndarray
        vector c

    Returns
    -------
    triple product : float
        calculated triple product

    Examples
    --------
    >>> from skrobot.coordinates.math import triple_product
    >>> triple_product([1, 1, 1], [1, 1, 1], [1, 1, 1])
    0
    >>> triple_product([1, 0, 0], [0, 1, 0], [0, 0, 1])
    1
    """
    return np.dot(a, np.cross(b, c))


def sr_inverse(J, k=1.0, weight_vector=None):
    """Returns SR-inverse of given Jacobian.

    Calculate Singularity-Robust Inverse
    See: `Inverse Kinematic Solutions With Singularity Robustness \
          for Robot Manipulator Control`

    Parameters
    ----------
    J : numpy.ndarray
        jacobian
    k : float
        coefficients
    weight_vector : None or numpy.ndarray
        weight vector

    Returns
    -------
    ret : numpy.ndarray
        result of SR-inverse
    """
    if J.ndim == 3:
        return batch_sr_inverse(J, k, weight_vector=weight_vector)
    r, _ = J.shape

    # without weight
    if weight_vector is None:
        return sr_inverse_org(J, k)

    # k=0 with uniform weight degenerates to the plain pseudo-inverse.
    # With a non-uniform weight we must still respect it, otherwise any
    # per-DoF weighting is silently dropped when the Jacobian is
    # well-conditioned (pre-existing bug that breaks fullbody IK
    # base_weight and joint-limit weighting at high manipulability).
    if k == 0.0:
        w0 = weight_vector[0]
        if np.all(weight_vector == w0):
            return np.linalg.pinv(J)
        if not np.all(np.isfinite(weight_vector)) \
                or np.any(np.asarray(weight_vector) < 0):
            raise ValueError(
                'weight_vector must be finite and non-negative, got {}'
                .format(weight_vector))
        weight_matrix = np.diag(weight_vector)
        return np.matmul(
            weight_matrix,
            np.matmul(J.T, np.linalg.pinv(
                np.matmul(J, np.matmul(weight_matrix, J.T)))))

    # with weight
    weight_matrix = np.diag(weight_vector)

    # umat = J W J^T + kI
    # ret = W J^T (J W J^T + kI)^(-1)
    # Instead of computing inverse, solve Ax=b where A=umat, b=weight_J,
    # x=ret.T
    weight_J = np.matmul(weight_matrix, J.T)
    umat = np.matmul(J, weight_J) + k * np.eye(r)
    ret = np.linalg.solve(umat, weight_J.T).T
    return ret


def sr_inverse_org(J, k=1.0):
    """Return SR-inverse of given J

    Definition of SR-inverse is following.

    :math:`J^* = J^T(JJ^T + kI_m)^{-1}`

    Parameters
    ----------
    J : numpy.ndarray
        jacobian
    k : float
        coefficients

    Returns
    -------
    sr_inverse : numpy.ndarray
        calculated SR-inverse
    """
    r, _ = J.shape
    # We want J^T * (JJ^T + kI)^(-1)
    # This equals (solve((JJ^T + kI), J))^T since (JJ^T + kI) is symmetric
    umat = np.matmul(J, J.T) + k * np.eye(r)
    return np.linalg.solve(umat, J).T


def batch_sr_inverse(J_batch, k_values, weight_vector=None):
    """Compute the SR-inverse for a batch of Jacobian matrices.

    This function computes the SR-inverse for each matrix in a batch by
    applying a regularization term scaled by `k_values` and optionally
    using a weighted pseudo-inverse if `weight_vector` is provided.

    Parameters
    ----------
    J_batch : ndarray
        A 3D numpy array of shape (batch_size, r, c) where each
        slice (J_batch[i]) represents a Jacobian matrix.
    k_values : ndarray
        A 1D numpy array of length batch_size, where each element
        k_values[i] represents the regularization parameter
        for the i-th matrix in the batch.
    weight_vector : ndarray, optional
        A 1D numpy array of length c (the number of columns in
        each Jacobian matrix), which is used to create a diagonal
        weight matrix W. If None, the identity matrix is used as
        the weight matrix (default is None).

    Returns
    -------
    ndarray
        A 3D numpy array of shape (batch_size, c, r), where each slice
        is the SR-inverse of the corresponding Jacobian matrix in the
        input batch.

    Notes
    -----
    The SR-inverse is computed using the formula:
        (W*J^T*(J*W*J^T + k*I)^-1),
    where J is the Jacobian matrix, W is the weight matrix
    (either identity or derived from `weight_vector`),
    J^T is the transpose of J, I is the identity matrix, and k
    is the regularization parameter.
    """
    batch_size, r, c = J_batch.shape
    I = np.eye(r)
    # Adjust k_values to be shape (batch_size, r, r) for broadcasting
    k_matrix = k_values[:, np.newaxis, np.newaxis] * np.tile(
        I, (batch_size, 1, 1))
    if weight_vector is None:
        W = np.eye(c)
    else:
        W = np.diag(weight_vector)
    W = W.reshape((c, c))
    J_T = J_batch.transpose(0, 2, 1)
    weighted_J_T = np.matmul(W, J_T)
    umat = np.matmul(J_batch, weighted_J_T) + k_matrix
    # Instead of computing inverse, solve Ax=b for each matrix in batch
    # A=umat[i], b=weighted_J_T[i], x=sr_inverse[i].T
    sr_inverse = np.linalg.solve(
        umat, weighted_J_T.transpose(0, 2, 1)).transpose(0, 2, 1)
    return sr_inverse


def jacobian_inverse(J, manipulability_limit=0.1,
                     manipulability_gain=0.001,
                     weight=None):
    """Calculate the pseudo-inverse or SR-inverse depending on manipulability.

    """
    if J.ndim == 2:  # Single Jacobian matrix
        m = manipulability(J)
        if m < manipulability_limit:
            k = manipulability_gain * ((1.0 - m / manipulability_limit) ** 2)
        else:
            k = 0
        return sr_inverse(J, k, weight)

    batch_size, r, c = J.shape
    # Calculate manipulability for each Jacobian
    m = manipulability(J)

    # Calculate k values for the entire batch based on manipulability
    k_values = np.zeros(batch_size)
    low_manipulability_mask = m < manipulability_limit
    if np.any(low_manipulability_mask):
        k_values[low_manipulability_mask] = manipulability_gain * (
            (1.0 - m[low_manipulability_mask] / manipulability_limit) ** 2)

    # Compute SR-inverse for the entire batch using calculated k values
    sr_inverses = batch_sr_inverse(J, k_values, weight)
    # Return single matrix or batch depending on input
    return sr_inverses


def manipulability(J):
    """Compute manipulability for a single matrix or each matrix in a batch.

    This function can handle both a single Jacobian matrix and a batch of
    Jacobian matrices. For a single matrix, it returns the manipulability
    as a float. For a batch, it returns an array of manipulability values.

    Definition of manipulability is following.

    :math:`w = \\sqrt{\\det J(\\theta)J^T(\\theta)}`

    Parameters
    ----------
    J : numpy.ndarray
        Jacobian matrix or batch of Jacobian matrices. It should be of
        shape (n, m) for a single matrix or (batch_size, n, m) for a batch.

    Returns
    -------
    w : float
        Manipulability or array of manipulability values.
    """
    if J.ndim == 2:  # Single matrix case
        return np.sqrt(max(0.0, np.linalg.det(np.matmul(J, J.T))))
    elif J.ndim == 3:  # Batch of matrices
        batch_size, _, _ = J.shape
        JJT = np.matmul(J, np.transpose(J, axes=(0, 2, 1)))
        det_JJT = np.linalg.det(JJT)
        det_JJT = np.maximum(0.0, det_JJT)  # Ensure non-negative before sqrt
        w = np.sqrt(det_JJT)
        return w
    else:
        raise ValueError("Input must be a 2D or 3D numpy array")


def midpoint(p, a, b):
    """Return midpoint

    Parameters
    ----------
    p : float
        ratio of a:b
    a : numpy.ndarray
        vector
    b : numpy.ndarray
        vector

    Returns
    -------
    midpoint : numpy.ndarray
        midpoint

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import midpoint
    >>> midpoint(0.5, np.ones(3), np.zeros(3))
    >>> array([0.5, 0.5, 0.5])
    """
    return a + (b - a) * p


def interpolate_rotation_matrices(p, r1, r2):
    """Interpolate between two rotation matrices.

    Performs spherical linear interpolation (SLERP) between two rotation
    matrices. This gives a smooth rotation path from r1 to r2.

    Parameters
    ----------
    p : float
        Interpolation parameter in [0, 1]. When p=0, returns r1.
        When p=1, returns r2. When p=0.5, returns the midpoint rotation.
    r1 : numpy.ndarray
        Starting 3x3 rotation matrix
    r2 : numpy.ndarray
        Ending 3x3 rotation matrix

    Returns
    -------
    r : numpy.ndarray
        Interpolated 3x3 rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import interpolate_rotation_matrices
    >>> interpolate_rotation_matrices(0.5,
            np.eye(3),
            np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    array([[ 0.70710678,  0.        ,  0.70710678],
           [ 0.        ,  1.        ,  0.        ],
           [-0.70710678,  0.        ,  0.70710678]])
    >>> from skrobot.coordinates.math import matrix2ypr
    >>> np.rad2deg(matrix2ypr(interpolate_rotation_matrices(0.5,
                   np.eye(3),
                   np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))))
    array([ 0., 45.,  0.])
    """
    r1 = _check_valid_rotation(r1)
    r2 = _check_valid_rotation(r2)
    r = np.matmul(r1.T, r2)
    omega = rotation_matrix_to_axis_angle_vector(r)
    r = axis_angle_vector_to_rotation_matrix(omega, p)
    return np.matmul(r1, r)


def midrot(p, r1, r2):
    """Returns mid (or p) rotation matrix of given two matrix r1 and r2.

    .. deprecated::
        This function is deprecated. Use `interpolate_rotation_matrices` instead.

    Parameters
    ----------
    p : float
        ratio of r1:r2
    r1 : numpy.ndarray
        3x3 rotation matrix
    r2 : numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    r : numpy.ndarray
        3x3 rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import midrot
    >>> midrot(0.5,
            np.eye(3),
            np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    array([[ 0.70710678,  0.        ,  0.70710678],
           [ 0.        ,  1.        ,  0.        ],
           [-0.70710678,  0.        ,  0.70710678]])
    >>> from skrobot.coordinates.math import rpy_angle
    >>> np.rad2deg(rpy_angle(midrot(0.5,
                   np.eye(3),
                   np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])))[0])
    array([ 0., 45.,  0.])
    """
    warnings.warn(
        'Function `midrot` is deprecated. '
        'Please use `interpolate_rotation_matrices` instead',
        DeprecationWarning,
        stacklevel=2)
    return interpolate_rotation_matrices(p, r1, r2)


def transform(m, v):
    """Return transform m v

    Parameters
    ----------
    m : numpy.ndarray
        3 x 3 rotation matrix.
    v  : numpy.ndarray or list
        input vector.

    Returns
    -------
    np.matmul(m, v) : numpy.ndarray
        transformed vector.
    """
    m = np.array(m)
    v = np.array(v)
    return np.matmul(m, v)


def rotation_matrix(theta, axis, skip_normalization=False):
    """Return the rotation matrix.

    Return the rotation matrix associated with counterclockwise rotation
    about the given axis by theta radians.

    Parameters
    ----------
    theta : float
        radian
    axis : str or list or numpy.ndarray
        rotation axis such that 'x', 'y', 'z'
        [0, 0, 1], [0, 1, 0], [1, 0, 0]
    skip_normalization : bool
        if `True`, skip normalization for axis.

    Returns
    -------
    rot : numpy.ndarray
        rotation matrix about the given axis by theta radians.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rotation_matrix
    >>> rotation_matrix(np.pi / 2.0, [1, 0, 0])
    array([[ 1.00000000e+00,  0.00000000e+00,  0.00000000e+00],
           [ 0.00000000e+00,  2.22044605e-16, -1.00000000e+00],
           [ 0.00000000e+00,  1.00000000e+00,  2.22044605e-16]])
    >>> rotation_matrix(np.pi / 2.0, 'y')
    array([[ 2.22044605e-16,  0.00000000e+00,  1.00000000e+00],
           [ 0.00000000e+00,  1.00000000e+00,  0.00000000e+00],
           [-1.00000000e+00,  0.00000000e+00,  2.22044605e-16]])
    """
    if not skip_normalization:
        axis = convert_to_axis_vector(axis)
        axis = axis / np.sqrt(np.dot(axis, axis))
    c = np.cos(theta)
    s = np.sin(theta)
    C = 1.0 - c
    x, y, z = axis[0], axis[1], axis[2]
    xs, ys, zs = x * s, y * s, z * s
    xC, yC, zC = x * C, y * C, z * C
    xyC = x * yC
    yzC = y * zC
    zxC = z * xC
    out = np.empty((3, 3))
    out[0, 0] = x * xC + c
    out[0, 1] = xyC - zs
    out[0, 2] = zxC + ys
    out[1, 0] = xyC + zs
    out[1, 1] = y * yC + c
    out[1, 2] = yzC - xs
    out[2, 0] = zxC - ys
    out[2, 1] = yzC + xs
    out[2, 2] = z * zC + c
    return out


def rotate_vector_by_axis_angle(vec, theta, axis):
    """Rotate a vector around an axis by an angle.

    Parameters
    ----------
    vec : list or numpy.ndarray
        target vector
    theta : float
        rotation angle in radian
    axis : list or numpy.ndarray or str
        axis of rotation.

    Returns
    -------
    rotated_vec : numpy.ndarray
        rotated vector.

    See Also
    --------
    skrobot.coordinates.Coordinates.rotate_vector :
        rotate a vector by a coordinate's own rotation, rather than by an
        axis and an angle.

    Examples
    --------
    >>> from numpy import pi
    >>> from skrobot.coordinates.math import rotate_vector_by_axis_angle
    >>> rotate_vector_by_axis_angle([1, 0, 0], pi / 6.0, [1, 0, 0])
    array([1., 0., 0.])
    >>> rotate_vector_by_axis_angle([1, 0, 0], pi / 6.0, [0, 1, 0])
    array([ 0.8660254,  0.       , -0.5      ])
    >>> rotate_vector_by_axis_angle([1, 0, 0], pi / 6.0, [0, 0, 1])
    array([0.8660254, 0.5      , 0.       ])
    """
    rot = rotation_matrix(theta, axis)
    rotated_vec = transform(rot, vec)
    return rotated_vec


def rotate_vector(vec, theta, axis):
    """Rotate a vector around an axis by an angle.

    .. deprecated::
        The name reads like
        :meth:`skrobot.coordinates.Coordinates.rotate_vector`, which rotates
        by a coordinate's own rotation instead. Use
        :func:`rotate_vector_by_axis_angle`.

    Parameters
    ----------
    vec : list or numpy.ndarray
        target vector
    theta : float
        rotation angle in radian
    axis : list or numpy.ndarray or str
        axis of rotation.

    Returns
    -------
    rotated_vec : numpy.ndarray
        rotated vector.
    """
    warnings.warn(
        'rotate_vector is deprecated because the name reads like '
        "Coordinates.rotate_vector, which rotates by a coordinate's own "
        'rotation rather than by an axis and an angle. Use '
        'rotate_vector_by_axis_angle instead.',
        DeprecationWarning,
        stacklevel=2)
    return rotate_vector_by_axis_angle(vec, theta, axis)


def rotate_matrix_by_axis_angle(matrix, theta, axis, world=None,
                                skip_normalization=False):
    """Rotate a rotation matrix around an axis by an angle.

    Parameters
    ----------
    matrix : numpy.ndarray
        3x3 rotation matrix to rotate
    theta : float
        rotation angle in radian
    axis : list or numpy.ndarray or str
        axis of rotation.
    world : bool or None
        if None or False, rotate about ``matrix``'s own axes, i.e. multiply
        the new rotation from the right. Otherwise rotate about the world
        axes, i.e. multiply from the left.
    skip_normalization : bool
        if True, skip normalization of ``axis``.

    Returns
    -------
    rotated_matrix : numpy.ndarray
        3x3 rotation matrix
    """
    if world is False or world is None:
        return np.dot(
            matrix,
            rotation_matrix(theta, axis,
                            skip_normalization=skip_normalization))
    return np.dot(
        rotation_matrix(theta, axis, skip_normalization=skip_normalization),
        matrix)


def rotate_matrix(matrix, theta, axis, world=None, skip_normalization=False):
    """Rotate a rotation matrix around an axis by an angle.

    .. deprecated::
        Renamed for symmetry with :func:`rotate_vector_by_axis_angle`. Use
        :func:`rotate_matrix_by_axis_angle`.

    Parameters
    ----------
    matrix : numpy.ndarray
        3x3 rotation matrix to rotate
    theta : float
        rotation angle in radian
    axis : list or numpy.ndarray or str
        axis of rotation.
    world : bool or None
        if None or False, rotate about ``matrix``'s own axes. Otherwise
        rotate about the world axes.
    skip_normalization : bool
        if True, skip normalization of ``axis``.

    Returns
    -------
    rotated_matrix : numpy.ndarray
        3x3 rotation matrix
    """
    warnings.warn(
        'rotate_matrix is deprecated. Use rotate_matrix_by_axis_angle '
        'instead.',
        DeprecationWarning,
        stacklevel=2)
    return rotate_matrix_by_axis_angle(
        matrix, theta, axis, world=world,
        skip_normalization=skip_normalization)


def rpy_matrix(az, ay, ax):
    """Return rotation matrix from yaw-pitch-roll

    This function creates a new rotation matrix which has been
    rotated ax radian around x-axis in WORLD, ay radian around y-axis in WORLD,
    and az radian around z axis in WORLD, in this order. These angles can be
    extracted by the rpy function.

    Parameters
    ----------
    az : float
        rotated around z-axis(yaw) in radian.
    ay : float
        rotated around y-axis(pitch) in radian.
    ax : float
        rotated around x-axis(roll) in radian.

    Returns
    -------
    r : numpy.ndarray
        rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rpy_matrix
    >>> yaw = np.pi / 2.0
    >>> pitch = np.pi / 3.0
    >>> roll = np.pi / 6.0
    >>> rpy_matrix(yaw, pitch, roll)
    array([[ 1.11022302e-16, -8.66025404e-01,  5.00000000e-01],
           [ 5.00000000e-01,  4.33012702e-01,  7.50000000e-01],
           [-8.66025404e-01,  2.50000000e-01,  4.33012702e-01]])
    """
    r = rotation_matrix(ax, 'x')
    r = rotate_matrix_by_axis_angle(r, ay, 'y', world=True)
    r = rotate_matrix_by_axis_angle(r, az, 'z', world=True)
    return r


def rpy_angle(matrix):
    """Decomposing a rotation matrix to yaw-pitch-roll.

    .. deprecated::
        This function is deprecated and confusing. Use matrix2ypr() or matrix2rpy() instead.
        matrix2ypr() returns [yaw, pitch, roll] and matrix2rpy() returns [roll, pitch, yaw].

    Parameters
    ----------
    matrix : list or numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    rpy : tuple(numpy.ndarray, numpy.ndarray)
        pair of rpy in yaw-pitch-roll order.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rpy_matrix
    >>> from skrobot.coordinates.math import rpy_angle
    >>> yaw = np.pi / 2.0
    >>> pitch = np.pi / 3.0
    >>> roll = np.pi / 6.0
    >>> rot = rpy_matrix(yaw, pitch, roll)
    >>> rpy_angle(rot)
    (array([1.57079633, 1.04719755, 0.52359878]),
     array([ 4.71238898,  2.0943951 , -2.61799388]))
    """
    warnings.warn(
        "rpy_angle() is deprecated and confusing. Use matrix2ypr() for [yaw, pitch, roll] "
        "or matrix2rpy() for [roll, pitch, yaw] instead.",
        DeprecationWarning,
        stacklevel=2
    )
    if np.sqrt(matrix[1, 0] ** 2 + matrix[0, 0] ** 2) < _EPS:
        a = 0.0
    else:
        a = np.arctan2(matrix[1, 0], matrix[0, 0])
    sa = np.sin(a)
    ca = np.cos(a)
    b = np.arctan2(-matrix[2, 0], ca * matrix[0, 0] + sa * matrix[1, 0])
    c = np.arctan2(sa * matrix[0, 2] - ca * matrix[1, 2],
                   -sa * matrix[0, 1] + ca * matrix[1, 1])
    rpy = np.array([a, b, c])

    a = a + np.pi
    sa = np.sin(a)
    ca = np.cos(a)
    b = np.arctan2(-matrix[2, 0], ca * matrix[0, 0] + sa * matrix[1, 0])
    c = np.arctan2(sa * matrix[0, 2] - ca * matrix[1, 2],
                   -sa * matrix[0, 1] + ca * matrix[1, 1])
    return rpy, np.array([a, b, c])


def matrix2ypr(matrix):
    """Convert rotation matrix to yaw-pitch-roll angles.

    This function extracts yaw, pitch, roll angles from a rotation matrix.

    Parameters
    ----------
    matrix : numpy.ndarray
        3x3 rotation matrix, or (N, 3, 3) rotation matrices

    Returns
    -------
    angles : numpy.ndarray
        Array of [yaw, pitch, roll] angles in radians, or (N, 3) for a
        batched input
        - yaw: rotation around Z-axis
        - pitch: rotation around Y-axis
        - roll: rotation around X-axis

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import ypr2matrix, matrix2ypr
    >>> yaw, pitch, roll = np.pi/6, np.pi/4, np.pi/3
    >>> rot = ypr2matrix(yaw, pitch, roll)
    >>> angles = matrix2ypr(rot)
    >>> np.allclose(angles, [yaw, pitch, roll])
    True
    >>> print("Yaw: {:.3f}, Pitch: {:.3f}, Roll: {:.3f}".format(angles[0], angles[1], angles[2]))
    Yaw: 0.524, Pitch: 0.785, Roll: 1.047
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    # Index the last two axes so the same expressions serve a single 3x3
    # matrix and a stack of them.
    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20 = matrix[..., 2, 0]

    # At gimbal lock the yaw is arbitrary; pin it to 0 and let roll absorb
    # the rotation, otherwise arctan2 would be fed two zeros.
    yaw = np.where(np.sqrt(m10 ** 2 + m00 ** 2) < _EPS,
                   0.0, np.arctan2(m10, m00))

    sin_yaw = np.sin(yaw)
    cos_yaw = np.cos(yaw)
    pitch = np.arctan2(-m20, cos_yaw * m00 + sin_yaw * m10)
    roll = np.arctan2(sin_yaw * m02 - cos_yaw * m12,
                      -sin_yaw * m01 + cos_yaw * m11)

    return np.stack([yaw, pitch, roll], axis=-1)


def matrix2rpy(matrix):
    """Extract roll, pitch, yaw angles from rotation matrix.

    This function returns angles in roll-pitch-yaw order (X-Y-Z rotation order).

    Parameters
    ----------
    matrix : numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    angles : numpy.ndarray
        Array of [roll, pitch, yaw] angles in radians
        - roll: rotation around X-axis
        - pitch: rotation around Y-axis
        - yaw: rotation around Z-axis

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rpy_matrix, matrix2rpy
    >>> roll, pitch, yaw = np.pi/3, np.pi/4, np.pi/6
    >>> rot = rpy_matrix(yaw, pitch, roll)  # Note: rpy_matrix takes yaw first
    >>> angles = matrix2rpy(rot)
    >>> np.allclose(angles, [roll, pitch, yaw])
    True
    >>> print("Roll: {:.3f}, Pitch: {:.3f}, Yaw: {:.3f}".format(angles[0], angles[1], angles[2]))
    Roll: 1.047, Pitch: 0.785, Yaw: 0.524
    """
    # Convert from [yaw, pitch, roll] to [roll, pitch, yaw]
    return matrix2ypr(matrix)[..., ::-1]


def ypr2matrix(yaw, pitch, roll):
    """Create rotation matrix from yaw, pitch, roll angles.

    This is a clearly named wrapper around rpy_matrix that explicitly
    indicates the parameter order. The rotation is applied in Z-Y-X order
    (yaw around Z, then pitch around Y, then roll around X).

    Parameters
    ----------
    yaw : float
        Rotation around Z-axis in radians
    pitch : float
        Rotation around Y-axis in radians
    roll : float
        Rotation around X-axis in radians

    Returns
    -------
    matrix : numpy.ndarray
        3x3 rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import ypr2matrix, matrix2ypr
    >>> yaw, pitch, roll = np.pi/6, np.pi/4, np.pi/3
    >>> rot = ypr2matrix(yaw, pitch, roll)
    >>> recovered = matrix2ypr(rot)
    >>> np.allclose(recovered, [yaw, pitch, roll])
    True

    # Compare with rpy_matrix (which has same parameter order)
    >>> from skrobot.coordinates.math import rpy_matrix
    >>> rot_old = rpy_matrix(yaw, pitch, roll)
    >>> np.allclose(rot, rot_old)
    True
    """
    return rpy_matrix(yaw, pitch, roll)


def rpy2matrix(roll, pitch, yaw):
    """Create rotation matrix from roll, pitch, yaw angles.

    This function takes parameters in roll-pitch-yaw order (X-Y-Z rotation order),
    which is more intuitive for many applications. The rotation is applied as:
    roll around X, then pitch around Y, then yaw around Z.

    Parameters
    ----------
    roll : float
        Rotation around X-axis in radians
    pitch : float
        Rotation around Y-axis in radians
    yaw : float
        Rotation around Z-axis in radians

    Returns
    -------
    matrix : numpy.ndarray
        3x3 rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rpy2matrix, matrix2rpy
    >>> roll, pitch, yaw = np.pi/3, np.pi/4, np.pi/6
    >>> rot = rpy2matrix(roll, pitch, yaw)
    >>> recovered = matrix2rpy(rot)
    >>> np.allclose(recovered, [roll, pitch, yaw])
    True

    # Verify rotation order: X then Y then Z
    >>> # Pure rotations should work correctly
    >>> rot_x = rpy2matrix(np.pi/2, 0, 0)
    >>> rot_y = rpy2matrix(0, np.pi/2, 0)
    >>> rot_z = rpy2matrix(0, 0, np.pi/2)
    """
    return rpy_matrix(yaw, pitch, roll)


def rpy2homogeneous(roll, pitch, yaw):
    """Create a 4x4 homogeneous transform (rotation only) from roll/pitch/yaw.

    Convenience wrapper that embeds :func:`rpy2matrix` in a 4x4 homogeneous
    matrix with zero translation.  ``rpy`` is the extrinsic X-Y-Z (fixed-axis)
    roll, pitch, yaw triple, i.e. ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` -- the
    same convention as URDF ``<origin rpy="...">``.  Use :func:`xyzrpy2matrix`
    when you also need a translation, and :func:`matrix2xyzrpy` to invert.

    Parameters
    ----------
    roll : float
        Rotation around the X-axis in radians.
    pitch : float
        Rotation around the Y-axis in radians.
    yaw : float
        Rotation around the Z-axis in radians.

    Returns
    -------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rpy2homogeneous
    >>> T = rpy2homogeneous(0.1, 0.2, 0.3)
    >>> T.shape
    (4, 4)
    >>> np.allclose(T[:3, 3], 0)
    True
    """
    matrix = np.eye(4)
    matrix[:3, :3] = rpy2matrix(roll, pitch, yaw)
    return matrix


def normalize_vector(v, ord=2):
    """Return normalized vector

    Parameters
    ----------
    v : list or numpy.ndarray
        vector
    ord : int (optional)
        ord of np.linalg.norm

    Returns
    -------
    v : numpy.ndarray
        normalized vector

    Examples
    --------
    >>> from skrobot.coordinates.math import normalize_vector
    >>> normalize_vector([1, 1, 1])
    array([0.57735027, 0.57735027, 0.57735027])
    >>> normalize_vector([0, 0, 0])
    array([0., 0., 0.])
    """
    # ``np.asarray`` skips the copy when ``v`` is already a float64
    # ndarray (typical for internal callers — joint axes, IK rotation
    # residuals, etc.).  The division below always yields a fresh
    # array, so returning an aliased view in the non-zero path is safe.
    # The zero-norm branch explicitly copies to keep the old contract
    # of always handing back an independent array.
    v = np.asarray(v, dtype=np.float64)
    if ord == 2:
        # Scalar ``math.sqrt`` on the 0-d norm_squared is markedly
        # cheaper than ``np.sqrt``, which wraps its result in a 0-d
        # ndarray.  Same L2 formula as before.
        norm_squared = np.dot(v, v)
        if norm_squared == 0:
            return v.copy()
        norm = math.sqrt(norm_squared)
    else:
        norm = np.linalg.norm(v, ord=ord)
        if norm == 0:
            return v.copy()
    return v / norm


def matrix2quaternion(m):
    """Returns quaternion of given rotation matrix.

    Parameters
    ----------
    m : list or numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    quaternion : numpy.ndarray
        quaternion [w, x, y, z] order

    Examples
    --------
    >>> import numpy
    >>> from skrobot.coordinates.math import matrix2quaternion
    >>> matrix2quaternion(np.eye(3))
    array([1., 0., 0., 0.])
    """
    m = np.asarray(m, dtype=np.float64)
    if m.ndim == 2:
        # Cache the nine scalars once; the branches below dereference
        # several of them multiple times.
        m00 = m[0, 0]
        m01 = m[0, 1]
        m02 = m[0, 2]
        m10 = m[1, 0]
        m11 = m[1, 1]
        m12 = m[1, 2]
        m20 = m[2, 0]
        m21 = m[2, 1]
        m22 = m[2, 2]
        tr = m00 + m11 + m22
        if tr > 0:
            S = math.sqrt(tr + 1.0) * 2
            qw = 0.25 * S
            qx = (m21 - m12) / S
            qy = (m02 - m20) / S
            qz = (m10 - m01) / S
        elif (m00 > m11) and (m00 > m22):
            S = math.sqrt(1. + m00 - m11 - m22) * 2
            qw = (m21 - m12) / S
            qx = 0.25 * S
            qy = (m01 + m10) / S
            qz = (m02 + m20) / S
        elif m11 > m22:
            S = math.sqrt(1. + m11 - m00 - m22) * 2
            qw = (m02 - m20) / S
            qx = (m01 + m10) / S
            qy = 0.25 * S
            qz = (m12 + m21) / S
        else:
            S = math.sqrt(1. + m22 - m00 - m11) * 2
            qw = (m10 - m01) / S
            qx = (m02 + m20) / S
            qy = (m12 + m21) / S
            qz = 0.25 * S
        return np.array([qw, qx, qy, qz])
    elif m.ndim == 3:
        r1, r2, r3 = m[:, 0, :], m[:, 1, :], m[:, 2, :]
        r11, r12, r13 = r1[:, 0], r1[:, 1], r1[:, 2]
        r21, r22, r23 = r2[:, 0], r2[:, 1], r2[:, 2]
        r31, r32, r33 = r3[:, 0], r3[:, 1], r3[:, 2]

        q0 = 0.25 * (r11 + r22 + r33 + 1)
        q1 = 0.25 * (r11 - r22 - r33 + 1)
        q2 = 0.25 * (-r11 + r22 - r33 + 1)
        q3 = 0.25 * (-r11 - r22 + r33 + 1)

        q0[np.where(q0 < 0.0)] = 0.
        q1[np.where(q1 < 0.0)] = 0.
        q2[np.where(q2 < 0.0)] = 0.
        q3[np.where(q3 < 0.0)] = 0.

        q0 = np.sqrt(q0)
        q1 = np.sqrt(q1)
        q2 = np.sqrt(q2)
        q3 = np.sqrt(q3)

        ones = np.ones_like(r11)
        indices = np.arange(ones.shape[0])
        signs_array = np.array([
            [ones, np.sign(r32 - r23), np.sign(r13 - r31), np.sign(r21 - r12)],
            [np.sign(r32 - r23), ones, np.sign(r21 + r12), np.sign(r13 + r31)],
            [np.sign(r13 - r31), np.sign(r21 + r12), ones, np.sign(r32 + r23)],
            [np.sign(r21 - r12), np.sign(r31 + r13), np.sign(r32 + r23), ones],
        ])

        argmaxes = np.argmax(np.array([q0, q1, q2, q3]), axis=0)
        signs = signs_array[:, argmaxes, indices]

        res = np.array([q0, q1, q2, q3]).T * signs.T
        resq = res / np.linalg.norm(res, axis=1, keepdims=True)
        return resq
    else:
        raise ValueError(
            'Unsupported rotation matrix shape. '
            'Supports rotation matrices of (N, 3, 3) and (3, 3).')


def quaternion2matrix(q, normalize=False):
    """Returns matrix of given quaternion.

    Parameters
    ----------
    q : list or numpy.ndarray
        quaternion [w, x, y, z] order
    normalize : bool
        if normalize is True, input quaternion is normalized.

    Returns
    -------
    rot : numpy.ndarray
        3x3 rotation matrix

    Examples
    --------
    >>> import numpy
    >>> from skrobot.coordinates.math import quaternion2matrix
    >>> quaternion2matrix([1, 0, 0, 0])
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    """
    q = np.asarray(q)
    if normalize:
        q = quaternion_normalize(q)
    elif q.ndim == 1:
        # Scalar norm check on squared norm; threshold corresponds to
        # ``np.allclose``'s default |norm - 1| <= ~1.1e-5.
        nsq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
        if abs(nsq - 1.0) > 2.2e-5:
            raise ValueError("quaternion q's norm is not 1")
    else:
        norm = quaternion_norm(q)
        if not np.allclose(norm, 1.0):
            raise ValueError("quaternion q's norm is not 1")
    if q.ndim == 1:
        q0 = q[0]
        q1 = q[1]
        q2 = q[2]
        q3 = q[3]
        # Pre-compute shared products to avoid recomputing each entry.
        q0q0 = q0 * q0
        q1q1 = q1 * q1
        q2q2 = q2 * q2
        q3q3 = q3 * q3
        q0q1 = q0 * q1
        q0q2 = q0 * q2
        q0q3 = q0 * q3
        q1q2 = q1 * q2
        q1q3 = q1 * q3
        q2q3 = q2 * q3

        # ``np.empty`` rather than ``np.zeros``: every entry is assigned
        # below, so skipping the zero-fill is safe and a touch faster.
        m = np.empty((3, 3))
        m[0, 0] = q0q0 + q1q1 - q2q2 - q3q3
        m[0, 1] = 2 * (q1q2 - q0q3)
        m[0, 2] = 2 * (q1q3 + q0q2)

        m[1, 0] = 2 * (q1q2 + q0q3)
        m[1, 1] = q0q0 - q1q1 + q2q2 - q3q3
        m[1, 2] = 2 * (q2q3 - q0q1)

        m[2, 0] = 2 * (q1q3 - q0q2)
        m[2, 1] = 2 * (q2q3 + q0q1)
        m[2, 2] = q0q0 - q1q1 - q2q2 + q3q3
    elif q.ndim == 2:
        m = np.zeros((q.shape[0], 3, 3), dtype=np.float64)
        m[:, 0, 0] = q[:, 0] * q[:, 0] + \
            q[:, 1] * q[:, 1] - q[:, 2] * q[:, 2] - q[:, 3] * q[:, 3]
        m[:, 0, 1] = 2 * (q[:, 1] * q[:, 2] - q[:, 0] * q[:, 3])
        m[:, 0, 2] = 2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2])

        m[:, 1, 0] = 2 * (q[:, 1] * q[:, 2] + q[:, 0] * q[:, 3])
        m[:, 1, 1] = q[:, 0] * q[:, 0] - \
            q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2] - q[:, 3] * q[:, 3]
        m[:, 1, 2] = 2 * (q[:, 2] * q[:, 3] - q[:, 0] * q[:, 1])

        m[:, 2, 0] = 2 * (q[:, 1] * q[:, 3] - q[:, 0] * q[:, 2])
        m[:, 2, 1] = 2 * (q[:, 2] * q[:, 3] + q[:, 0] * q[:, 1])
        m[:, 2, 2] = q[:, 0] * q[:, 0] - \
            q[:, 1] * q[:, 1] - q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3]
    return m


def rotation_matrix_to_axis_angle_vector(m):
    """Convert rotation matrix to axis-angle representation as a vector.

    The magnitude of the returned vector represents the rotation angle,
    and its direction represents the rotation axis.

    Parameters
    ----------
    m : list or numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    axis_angle_vector : numpy.ndarray
        Axis-angle representation as a vector of shape (3,).
        The vector's magnitude is the rotation angle in radians [-pi, pi],
        and its direction is the rotation axis.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rotation_matrix_to_axis_angle_vector
    >>> rotation_matrix_to_axis_angle_vector(np.eye(3))
    array([0., 0., 0.])
    """
    # Scalar math: ``math.sqrt`` / ``math.atan`` on plain floats is
    # cheaper than the equivalent numpy scalar calls, and reusing the
    # norm to scale directly avoids a second ``normalize_vector``.
    q = matrix2quaternion(m)
    q_w = q[0]
    q1 = q[1]
    q2 = q[2]
    q3 = q[3]
    norm_sq = q1 * q1 + q2 * q2 + q3 * q3
    if norm_sq == 0:
        return np.zeros(3)
    norm = math.sqrt(norm_sq)
    theta = 2.0 * math.atan(norm / q_w)
    if theta > pi:
        theta -= 2.0 * pi
    elif theta < -pi:
        theta += 2.0 * pi
    scale = theta / norm
    return np.array([q1 * scale, q2 * scale, q3 * scale])


def matrix_log(m):
    """Returns matrix log of given rotation matrix, it returns [-pi, pi]

    .. deprecated::
        This function is deprecated. Use `rotation_matrix_to_axis_angle_vector` instead.

    Parameters
    ----------
    m : list or numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    matrixlog : numpy.ndarray
        vector of shape (3, )

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import matrix_log
    >>> matrix_log(np.eye(3))
    array([0., 0., 0.])
    """
    warnings.warn(
        'Function `matrix_log` is deprecated. '
        'Please use `rotation_matrix_to_axis_angle_vector` instead',
        DeprecationWarning,
        stacklevel=2)
    return rotation_matrix_to_axis_angle_vector(m)


def axis_angle_vector_to_rotation_matrix(omega, p=1.0):
    """Convert axis-angle vector representation to rotation matrix.

    Converts an axis-angle representation (where the vector direction
    is the rotation axis and magnitude is the rotation angle) to a
    rotation matrix using Rodrigues' formula.

    Parameters
    ----------
    omega : list or numpy.ndarray
        Axis-angle vector of shape (3,). The direction represents
        the rotation axis and the magnitude represents the rotation
        angle in radians.
    p : float, optional
        Interpolation parameter (default: 1.0). When p=1.0, returns
        the full rotation. When 0<p<1, returns partial rotation.

    Returns
    -------
    rot : numpy.ndarray
        3x3 rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import axis_angle_vector_to_rotation_matrix
    >>> axis_angle_vector_to_rotation_matrix([1, 1, 1])
    array([[ 0.22629564, -0.18300792,  0.95671228],
           [ 0.95671228,  0.22629564, -0.18300792],
           [-0.18300792,  0.95671228,  0.22629564]])
    >>> axis_angle_vector_to_rotation_matrix([1, 0, 0])
    array([[ 1.        ,  0.        ,  0.        ],
           [ 0.        ,  0.54030231, -0.84147098],
           [ 0.        ,  0.84147098,  0.54030231]])
    """
    w = np.linalg.norm(omega)
    amat = skew_symmetric_matrix(normalize_vector(omega))
    return np.eye(3) + np.sin(w * p) * amat + \
        (1.0 - np.cos(w * p)) * np.matmul(amat, amat)


def matrix_exponent(omega, p=1.0):
    """Returns exponent of given omega.

    .. deprecated::
        This function is deprecated. Use `axis_angle_vector_to_rotation_matrix` instead.

    This function is similar to cv2.Rodrigues.
    Convert rvec (which is log quaternion) to rotation matrix.

    Parameters
    ----------
    omega : list or numpy.ndarray
        vector of shape (3,)

    Returns
    -------
    rot : numpy.ndarray
        exponential matrix of given omega

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import matrix_exponent
    >>> matrix_exponent([1, 1, 1])
    array([[ 0.22629564, -0.18300792,  0.95671228],
           [ 0.95671228,  0.22629564, -0.18300792],
           [-0.18300792,  0.95671228,  0.22629564]])
    >>> matrix_exponent([1, 0, 0])
    array([[ 1.        ,  0.        ,  0.        ],
           [ 0.        ,  0.54030231, -0.84147098],
           [ 0.        ,  0.84147098,  0.54030231]])
    """
    warnings.warn(
        'Function `matrix_exponent` is deprecated. '
        'Please use `axis_angle_vector_to_rotation_matrix` instead',
        DeprecationWarning,
        stacklevel=2)
    return axis_angle_vector_to_rotation_matrix(omega, p)


def skew_symmetric_matrix(v):
    """Returns skew-symmetric matrix of given vector v.

    This function creates a skew-symmetric matrix (also known as an antisymmetric matrix)
    that represents the cross product operation as matrix multiplication.
    For any vectors a and v, the cross product v x a is equivalent to the matrix-vector
    product of the skew-symmetric matrix of v and the vector a.

    v × a = skew_symmetric_matrix(v) @ a

    .. math::
        \\left(
            \\begin{array}{ccc}
                0 & -v_2 & v_1 \\\\
                v_2 & 0 & -v_0 \\\\
                -v_1 & v_0 & 0
            \\end{array}
        \\right)

    Parameters
    ----------
    v : numpy.ndarray or list
        3D vector [v0, v1, v2]

    Returns
    -------
    matrix : numpy.ndarray
        3x3 skew-symmetric matrix.

    Examples
    --------
    >>> from skrobot.coordinates.math import skew_symmetric_matrix
    >>> skew_symmetric_matrix([1, 2, 3])
    array([[ 0, -3,  2],
           [ 3,  0, -1],
           [-2,  1,  0]])

    >>> # Verify cross product equivalence: v x a = [v]x @ a
    >>> import numpy as np
    >>> v = np.array([0, 1, 0])  # vector j
    >>> a = np.array([1, 0, 0])  # vector i
    >>>
    >>> # Expected result of v x a (j x i) is -k = [0, 0, -1]
    >>> cross_result = np.cross(v, a)
    >>> matrix_result = skew_symmetric_matrix(v) @ a
    >>>
    >>> print(f"np.cross(v, a) = {cross_result}")
    np.cross(v, a) = [ 0  0 -1]
    >>> print(f"skew_symmetric_matrix(v) @ a = {matrix_result}")
    skew_symmetric_matrix(v) @ a = [ 0.  0. -1.]
    >>>
    >>> np.allclose(cross_result, matrix_result)
    True
    """
    # Ensure v is a numpy array for consistent indexing
    v = np.asarray(v)
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def outer_product_matrix(v):
    """Returns skew-symmetric matrix of given v.

    .. deprecated::
        This function name is misleading. It actually returns a skew-symmetric matrix,
        not an outer product matrix. Use `skew_symmetric_matrix` instead.

    Returns following skew-symmetric matrix (incorrectly called "outer product matrix").

    .. math::
        \\left(
            \\begin{array}{ccc}
              0 & -v_2 & v_1 \\\\
              v_2 & 0 & -v_0 \\\\
              -v_1 & v_0 & 0
            \\end{array}
        \\right)

    Parameters
    ----------
    v : numpy.ndarray or list
        [x, y, z]

    Returns
    -------
    matrix : numpy.ndarray
        3x3 skew-symmetric matrix (NOT outer product matrix).

    Examples
    --------
    >>> from skrobot.coordinates.math import outer_product_matrix
    >>> outer_product_matrix([1, 2, 3])
    array([[ 0, -3,  2],
           [ 3,  0, -1],
           [-2,  1,  0]])
    """
    warnings.warn(
        'Function `outer_product_matrix` is deprecated and incorrectly named. '
        'It actually returns a skew-symmetric matrix, not an outer product matrix. '
        'Please use `skew_symmetric_matrix` instead',
        DeprecationWarning,
        stacklevel=2)
    return skew_symmetric_matrix(v)


def cross_product(a, b):
    """Return cross product.

    Parameters
    ----------
    a : numpy.ndarray
        3-dimensional vector.
    b : numpy.ndarray
        3-dimensional vector.

    Returns
    -------
    cross_prod : numpy.ndarray
        calculated cross product
    """
    # Cache the six scalar indices; ``a[i]`` inside ``np.array([...])``
    # re-dereferences through ndarray scalar lookup each time.
    a0 = a[0]
    a1 = a[1]
    a2 = a[2]
    b0 = b[0]
    b1 = b[1]
    b2 = b[2]
    return np.array([
        a1 * b2 - a2 * b1,
        a2 * b0 - a0 * b2,
        a0 * b1 - a1 * b0,
    ])


def quaternion2rpy(q):
    """Returns Roll-pitch-yaw angles of a given quaternion.

    Parameters
    ----------
    q : numpy.ndarray or list
        Quaternion in [w x y z] format.

    Returns
    -------
    rpy : tuple(numpy.ndarray, numpy.ndarray)
        Two arrays of yaw-pitch-roll angles, in radian, that describe the
        same rotation.

    Examples
    --------
    >>> from skrobot.coordinates.math import quaternion2rpy
    >>> quaternion2rpy([1, 0, 0, 0])
    (array([ 0., -0.,  0.]), array([3.14159265, 3.14159265, 3.14159265]))
    >>> quaternion2rpy([0, 1, 0, 0])
    (array([ 0.        , -0.        ,  3.14159265]),
     array([3.14159265, 3.14159265, 0.        ]))
    """
    q = to_numpy_array(q)
    # Delegate to matrix2ypr: it stays well conditioned at gimbal lock
    # (pitch = +/- pi/2), where extracting the angles straight from the
    # quaternion degenerates into atan2(0, 0).
    rpy = matrix2ypr(quaternion2matrix(q, normalize=True))
    # The other solution turns yaw and roll by half a turn and mirrors the
    # pitch, as in rpy_angle.
    yaw, pitch, roll = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    other_roll = np.where(roll > 0, roll - np.pi, roll + np.pi)
    return rpy, np.stack([yaw + np.pi, np.pi - pitch, other_roll], axis=-1)


def rpy2quaternion(rpy):
    """Return Quaternion from yaw-pitch-roll angles.

    Parameters
    ----------
    rpy : numpy.ndarray or list
        Vector of yaw-pitch-roll angles in radian.

    Returns
    -------
    quat : numpy.ndarray
        Quaternion in [w x y z] format.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rpy2quaternion
    >>> rpy2quaternion([0, 0, 0])
    array([1., 0., 0., 0.])
    >>> yaw = np.pi / 3.0
    >>> rpy2quaternion([yaw, 0, 0])
    array([0.8660254, 0.       , 0.       , 0.5      ])
    >>> rpy2quaternion([np.pi * 2 - yaw, 0, 0])
    array([-0.8660254, -0.       ,  0.       ,  0.5      ])
    """
    yaw, pitch, roll = rpy
    cr, cp, cy = cos(roll / 2.), cos(pitch / 2.), cos(yaw / 2.)
    sr, sp, sy = sin(roll / 2.), sin(pitch / 2.), sin(yaw / 2.)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        -cr * sp * sy + cp * cy * sr,
        cr * cy * sp + sr * cp * sy,
        cr * cp * sy - sr * cy * sp])


def rotation_matrix_from_rpy(rpy):
    """Returns Rotation matrix from yaw-pitch-roll angles.

    Parameters
    ----------
    rpy : numpy.ndarray or list
        Vector of yaw-pitch-roll angles in radian.

    Returns
    -------
    rot : numpy.ndarray
        3x3 rotation matrix

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rotation_matrix_from_rpy
    >>> rotation_matrix_from_rpy([0, np.pi / 3, 0])
    array([[ 0.5      ,  0.       ,  0.8660254],
           [ 0.       ,  1.       ,  0.       ],
           [-0.8660254,  0.       ,  0.5      ]])
    """
    return quaternion2matrix(quat_from_rpy(rpy))


def rotation_matrix_from_axis(
        first_axis=(1, 0, 0), second_axis=(0, 1, 0), axes='xy'):
    """Return rotation matrix orienting first_axis

    Parameters
    ----------
    first_axis : list or tuple or numpy.ndarray
        direction of first axis
    second_axis : list or tuple or numpy.ndarray
        direction of second axis.
        This input axis is normalized using Gram-Schmidt.
    axes : str
        valid inputs are 'xy', 'yx', 'xz', 'zx', 'yz', 'zy'.
        first index indicates first_axis's axis.

    Returns
    -------
    rotation_matrix : numpy.ndarray
        Rotation matrix

    Examples
    --------
    >>> from skrobot.coordinates.math import rotation_matrix_from_axis
    >>> rotation_matrix_from_axis((1, 0, 0), (0, 1, 0))
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    >>> rotation_matrix_from_axis((1, 1, 1), (0, 1, 0))
    array([[ 0.57735027, -0.40824829, -0.70710678],
           [ 0.57735027,  0.81649658,  0.        ],
           [ 0.57735027, -0.40824829,  0.70710678]])
    """
    if axes not in ['xy', 'yx', 'xz', 'zx', 'yz', 'zy']:
        raise ValueError("Valid axes are 'xy', 'yx', 'xz', 'zx', 'yz', 'zy'.")
    e1 = normalize_vector(first_axis)
    if np.linalg.norm(e1, ord=2) == 0:
        raise ValueError(
            'Invalid first_axis value. '
            'Norm of axis should be greater than 0.0. Get first_axis: ({})'.
            format(first_axis))
    e2 = normalize_vector(second_axis - np.dot(second_axis, e1) * e1)
    if np.linalg.norm(e2, ord=2) == 0:
        raise ValueError(
            'Invalid second_axis({}) with respect to first_axis({}).'
            .format(first_axis, second_axis))
    if axes in ['xy', 'zx', 'yz']:
        third_axis = cross_product(e1, e2)
    else:
        third_axis = cross_product(e2, e1)
    e3 = normalize_vector(
        third_axis - np.dot(third_axis, e1) * e1 - np.dot(third_axis, e2) * e2)
    first_index = ord(axes[0]) - ord('x')
    second_index = ord(axes[1]) - ord('x')
    third_index = ((first_index + 1) ^ (second_index + 1)) - 1
    indices = [first_index, second_index, third_index]
    return np.vstack([e1, e2, e3])[np.argsort(indices)].T


def rotation_matrix_z_to_axis(axis):
    """Create rotation matrix that aligns Z-axis to target axis direction.

    This is a convenience wrapper around rotation_matrix_from_axis that
    automatically selects an appropriate second axis (X or Y) to fully determine
    the rotation matrix. The resulting rotation matrix will transform the Z-axis
    [0, 0, 1] to point in the target axis direction.

    Difference from rotation_matrix_from_axis:
    - rotation_matrix_from_axis: Requires explicit specification of both axes
    - rotation_matrix_z_to_axis: Only requires target axis, automatically selects second axis

    This function is particularly useful for URDF cylinder primitives, which are
    defined with their central axis along the Z-axis.

    Parameters
    ----------
    axis : numpy.ndarray or list or tuple
        Target axis direction for Z-axis alignment (will be normalized).
        The Z-axis [0, 0, 1] of the resulting rotation matrix will be aligned
        with this direction.

    Returns
    -------
    rotation : numpy.ndarray
        3x3 rotation matrix R such that R @ [0, 0, 1] is parallel to axis.

    Examples
    --------
    >>> from skrobot.coordinates.math import rotation_matrix_z_to_axis
    >>> import numpy as np
    >>> # Align Z-axis with X-axis [1, 0, 0]
    >>> R = rotation_matrix_z_to_axis([1, 0, 0])
    >>> np.allclose(R @ [0, 0, 1], [1, 0, 0])
    True
    >>> # Align Z-axis with diagonal direction [0, 1, 1]
    >>> R = rotation_matrix_z_to_axis([0, 1, 1])
    >>> np.allclose(R @ [0, 0, 1], [0, 1/np.sqrt(2), 1/np.sqrt(2)])
    True

    See Also
    --------
    rotation_matrix_from_axis : Create rotation matrix from two explicit axes

    Notes
    -----
    The second axis is automatically chosen to avoid gimbal lock:
    - If the target axis is close to the X-axis, Y-axis is used as a hint
    - Otherwise, X-axis is used as a hint

    This ensures a stable rotation even when the target axis is aligned with
    or close to a cardinal axis.
    """
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    # Select second axis hint to avoid gimbal lock
    # If axis is close to X-axis, use Y-axis as hint; otherwise use X-axis
    if abs(axis[0]) < 0.9:
        second_axis = np.array([1, 0, 0])  # Use X-axis as hint
    else:
        second_axis = np.array([0, 1, 0])  # Use Y-axis as hint

    # Create rotation matrix with Z-axis aligned to target and X-axis hint
    return rotation_matrix_from_axis(
        first_axis=axis,
        second_axis=second_axis,
        axes='zx'
    )


def rodrigues(axis, theta=None, skip_normalization=False):
    """Rodrigues formula.

    See: `Rodrigues' rotation formula - Wikipedia
    <https://en.wikipedia.org/wiki/Rodrigues%27_rotation_formula>`_.

    See: `Axis-angle representation - Wikipedia
    <https://en.wikipedia.org/wiki/Axis%E2%80%93angle_representation>`_.

    Parameters
    ----------
    axis : numpy.ndarray or list
        If single axis, it should be [x, y, z] vector.
        If multiple axes, it should be an Nx3 matrix where each row is an axis.
        You can give axis-angle representation to `axis` if `theta` is None.
    theta: float, numpy.ndarray, or None (optional)
        If single theta, it is a float. For multiple rotations,
        it should be an Nx1 vector.
        If None is given, calculate theta from the norm of each axis.

    Returns
    -------
    mat : numpy.ndarray
        Rotation matrix or matrices. 3x3 if single axis,
        Nx3x3 if multiple axes.

    Examples
    --------
    >>> import numpy
    >>> from skrobot.coordinates.math import rodrigues
    >>> rodrigues([1, 0, 0], 0)
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    >>> rodrigues([[1, 1, 1], [0, 1, 0]], [np.pi, np.pi/2])
    array([[[ -0.33333333,  0.66666667,  0.66666667],
            [  0.66666667, -0.33333333,  0.66666667],
            [  0.66666667,  0.66666667, -0.33333333]],
           [[  0. ,  0. ,  1. ],
            [  0. ,  1. ,  0. ],
            [ -1. ,  0. ,  0. ]]])
    """
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim == 1:
        axis = axis[np.newaxis, :]  # Convert to 1x3 for single axis

    if theta is None:
        theta = np.linalg.norm(axis, axis=1)
    elif np.isscalar(theta):
        theta = np.full(axis.shape[0], theta, dtype=np.float64)

    # Normalize the axes
    # A zero vector has no direction. Leave it as is, which results in
    # the identity matrix (same as axis_angle_vector_to_rotation_matrix).
    axis_length = np.linalg.norm(axis, axis=1)
    axis_length[axis_length == 0] = 1.0
    norm = axis / axis_length[:, np.newaxis]

    # Cross-product matrix construction
    zeros = np.zeros(norm.shape[0])
    cross_prod = np.array([
        [zeros, -norm[:, 2], norm[:, 1]],
        [norm[:, 2], zeros, -norm[:, 0]],
        [-norm[:, 1], norm[:, 0], zeros]
    ]).transpose((2, 0, 1))  # Shape Nx3x3

    # Compute cosines and sines
    ctheta = np.cos(theta)
    stheta = np.sin(theta)

    # Eye matrix and cross-product terms
    eye_matrix = np.eye(3).reshape((1, 3, 3))
    cross_prod_stheta = cross_prod * stheta[:, np.newaxis, np.newaxis]
    cross_prod_squared = np.matmul(cross_prod, cross_prod)
    cross_prod_squared_ctheta = cross_prod_squared * (1 - ctheta)[
        :, np.newaxis, np.newaxis]

    # Sum the components
    mat = eye_matrix + cross_prod_stheta + cross_prod_squared_ctheta
    return mat.squeeze()  # Remove single-dimensional entries from the shape


def rotation_angle(mat, return_angular_velocity=False):
    """Inverse Rodrigues formula Convert Rotation-Matrix to Axis-Angle.

    Return theta and axis.
    If given unit matrix, return ``(None, None)``, or ``None`` if
    `return_angular_velocity` is True.

    Parameters
    ----------
    mat : numpy.ndarray
        rotation matrix, shape (3, 3)
    return_angular_velocity : bool, optional
        If True, returns the angular velocity vector
        instead of the axis-angle representation.

    Returns
    -------
    theta, axis or angular_velocity : tuple(float, numpy.ndarray)
    or numpy.ndarray
        Rotation angle in radian and rotation axis,
        or angular velocity vector if `return_angular_velocity` is True.

    Examples
    --------
    >>> import numpy
    >>> from skrobot.coordinates.math import rotation_angle
    >>> rotation_angle(numpy.eye(3))
    (None, None)
    >>> rotation_angle(numpy.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    (1.5707963267948966, array([0., 1., 0.]))
    """
    mat = _check_valid_rotation(mat)
    if np.array_equal(mat, np.eye(3)):
        if return_angular_velocity:
            return None
        else:
            return None, None
    # Rounding can push the cosine slightly outside of [-1, 1].
    cos_theta = np.clip((np.trace(mat) - 1) / 2, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if abs(theta) < _EPS:
        raise ValueError('Rotation Angle is too small. \nvalue : {}'.
                         format(theta))
    skew = np.array([mat[2, 1] - mat[1, 2],
                     mat[0, 2] - mat[2, 0],
                     mat[1, 0] - mat[0, 1]])
    if pi - theta < 1e-6:
        # Close to a half turn the skew-symmetric part of the matrix
        # vanishes (sin(theta) -> 0), so the axis is taken from the
        # symmetric part instead:
        #   (R + R^T) / 2 = cos(theta) I + (1 - cos(theta)) n n^T
        outer = ((mat + mat.T) / 2.0 - cos_theta * np.eye(3)) \
            / (1.0 - cos_theta)
        axis = outer[:, np.argmax(np.diag(outer))]
        axis = axis / np.linalg.norm(axis)
        # n and -n describe the same half turn. Otherwise the
        # skew-symmetric part gives the sign.
        if np.dot(axis, skew) < 0:
            axis = -axis
    else:
        axis = 1.0 / (2 * np.sin(theta)) * skew

    if return_angular_velocity:
        angular_velocity = axis * theta
        return angular_velocity

    return theta, axis


def rotation_distance(R1, R2, check=True):
    """Return the geodesic distance between two rotations.

    Computes the geodesic distance (shortest path on SO(3)) between
    two rotation matrices. This is equivalent to the angle of the
    relative rotation R1.T @ R2.

    Parameters
    ----------
    R1 : list or numpy.ndarray
        First rotation matrix (3x3) or axis-angle vector (3,).
    R2 : list or numpy.ndarray
        Second rotation matrix (3x3) or axis-angle vector (3,).
    check : bool, optional
        If True (default), validate that inputs are proper rotation matrices.
        Set to False for better performance when inputs are known to be valid.

    Returns
    -------
    angle : float
        Geodesic distance in radians (0 to pi).

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rotation_distance
    >>> rotation_distance(np.eye(3), np.eye(3))
    0.0
    >>> rotation_distance(
    ...     np.eye(3),
    ...     np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    1.5707963267948966
    >>> # Also accepts axis-angle vectors
    >>> rotation_distance([0, 0, 0], [0, 0, np.pi/2])  # doctest: +ELLIPSIS
    1.57079...
    """
    R1 = np.asarray(R1)
    R2 = np.asarray(R2)

    # If inputs are axis-angle vectors (shape (3,)), convert to rotation matrix
    if R1.shape == (3,):
        R1 = axis_angle_vector_to_rotation_matrix(R1)
    elif check:
        R1 = _check_valid_rotation(R1)

    if R2.shape == (3,):
        R2 = axis_angle_vector_to_rotation_matrix(R2)
    elif check:
        R2 = _check_valid_rotation(R2)

    # Relative rotation: R_rel = R1^T @ R2
    R_rel = R1.T @ R2

    # Geodesic distance = angle of relative rotation
    # angle = arccos((trace(R) - 1) / 2)
    trace = np.trace(R_rel)
    # Clip to handle numerical errors
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))

    return float(angle)


def quaternion_multiply(quaternion1, quaternion0):
    """Return multiplication of two quaternions.

    Parameters
    ----------
    quaternion0 : list or numpy.ndarray
        [w, x, y, z]
    quaternion1 : list or numpy.ndarray
        [w, x, y, z]

    Returns
    -------
    quaternion : numpy.ndarray
        [w, x, y, z]

    Examples
    --------
    >>> q = quaternion_multiply([4, 1, -2, 3], [8, -5, 6, 7])
    >>> numpy.allclose(q, [28, -44, -14, 48])
    True
    """
    quaternion1 = np.array(quaternion1)
    if quaternion1.ndim == 1:
        w0, x0, y0, z0 = quaternion0
        w1, x1, y1, z1 = quaternion1
        return np.array((
            -x1 * x0 - y1 * y0 - z1 * z0 + w1 * w0,
            x1 * w0 + y1 * z0 - z1 * y0 + w1 * x0,
            -x1 * z0 + y1 * w0 + z1 * x0 + w1 * y0,
            x1 * y0 - y1 * x0 + z1 * w0 + w1 * z0), dtype=np.float64)
    elif quaternion1.ndim == 2:
        w0, x0, y0, z0 = np.split(quaternion0, 4, 1)
        w1, x1, y1, z1 = np.split(quaternion1, 4, 1)
        result = np.array((
            -x1 * x0 - y1 * y0 - z1 * z0 + w1 * w0,
            x1 * w0 + y1 * z0 - z1 * y0 + w1 * x0,
            -x1 * z0 + y1 * w0 + z1 * x0 + w1 * y0,
            x1 * y0 - y1 * x0 + z1 * w0 + w1 * z0), dtype=np.float64)
        return np.transpose(np.squeeze(result)).reshape(
            quaternion1.shape[0], 4)
    else:
        raise ValueError


def quaternion_conjugate(quaternion):
    """Return conjugate of quaternion.

    Parameters
    ----------
    quaternion : list or numpy.ndarray
        quaternion [w, x, y, z]

    Returns
    -------
    conjugate of quaternion : numpy.ndarray
        [w, x, y, z]

    Examples
    --------
    >>> q0 = random_quaternion()
    >>> q1 = quaternion_conjugate(q0)
    >>> np.allclose(quaternion_multiply(q0, q1), [1.0, 0, 0, 0])
    True
    """
    quaternion = np.array(quaternion, dtype=np.float64)
    if quaternion.ndim == 1:
        return np.array((quaternion[0], -quaternion[1],
                         -quaternion[2], -quaternion[3]),
                        dtype=np.float64)
    elif quaternion.ndim == 2:
        return quaternion * np.array([[1, -1, -1, -1]])
    else:
        raise ValueError


def quaternion_inverse(quaternion):
    """Return inverse of quaternion.

    Parameters
    ----------
    quaternion : list or numpy.ndarray
        [w, x, y, z]

    Returns
    -------
    inverse of quaternion : numpy.ndarray
        [w, x, y, z]

    Examples
    --------
    >>> q0 = random_quaternion()
    >>> q1 = quaternion_inverse(q0)
    >>> np.allclose(quaternion_multiply(q0, q1), [1, 0, 0, 0])
    True
    """
    q = np.array(quaternion, dtype=np.float64)
    return quaternion_conjugate(q) / np.sum(
        q * q, axis=q.ndim - 1, keepdims=True)


def quaternion_slerp(q0, q1, fraction, spin=0, shortestpath=True):
    """Return spherical linear interpolation between two quaternions.

    Parameters
    ----------
    q0 : list or numpy.ndarray
        start quaternion in [w, x, y, z] order
    q1 : list or numpy.ndarray
        end quaternion in [w, x, y, z] order
    fraction : float
        ratio
    spin : int
        TODO
    shortestpath : bool
        TODO

    Returns
    -------
    quaternion : numpy.ndarray
        spherical linear interpolated quaternion in [w, x, y, z] order

    Examples
    --------
    >>> q0 = random_quaternion()
    >>> q1 = random_quaternion()
    >>> q = quaternion_slerp(q0, q1, 0.0)
    >>> numpy.allclose(q, q0)
    True
    >>> q = quaternion_slerp(q0, q1, 1.0, 1)
    >>> numpy.allclose(q, q1)
    True
    >>> q = quaternion_slerp(q0, q1, 0.5)
    >>> angle = math.acos(numpy.dot(q0, q))
    >>> numpy.allclose(2.0, math.acos(numpy.dot(q0, q1)) / angle) or \
        numpy.allclose(2.0, math.acos(-numpy.dot(q0, q1)) / angle)
    True
    """
    q0 = normalize_vector(q0)
    q1 = normalize_vector(q1)
    if fraction == 0.0:
        return q0
    elif fraction == 1.0:
        return q1
    d = np.dot(q0, q1)
    if abs(abs(d) - 1.0) < _EPS:
        return q0
    if shortestpath and d < 0.0:
        # invert rotation
        d = -d
        q1 *= -1.0
    theta = acos(d)
    angle = theta + spin * pi
    if abs(angle) < _EPS:
        return q0
    isin = 1.0 / sin(angle)
    q = (sin((1.0 - fraction) * angle) * q0
         + sin(fraction * angle) * q1) * isin
    return q


def quaternion_distance(q1, q2, absolute=False):
    """Return the distance of quaternion.

    Parameters
    ----------
    q1 : list or numpy.ndarray
    q2 : list or numpy.ndarray
        [w, x, y, z] order
    absolute : bool
        if True, return distance accounting for the sign ambiguity.

    Returns
    -------
    diff_theta : float
        distance of q1 and q2 in radian.

    Examples
    --------
    >>> from skrobot.coordinates.math import quaternion_distance
    >>> quaternion_distance([1, 0, 0, 0], [1, 0, 0, 0])
    0.0
    >>> quaternion_distance([1, 0, 0, 0], [0, 1, 0, 0])
    3.141592653589793
    >>> distance = quaternion_distance(
            [1, 0, 0, 0],
            [0.8660254, 0, 0.5, 0])
    >>> np.rad2deg(distance)
    60.00000021683236
    """
    q1 = to_numpy_array(q1)
    q2 = to_numpy_array(q2)
    dot = np.clip(np.sum(q1 * q2, q1.ndim - 1), -1, 1)
    if absolute is True:
        # q and -q are the same rotation, so fold the sign into the dot
        # product to get the shortest angle in [0, pi].
        dot = np.abs(dot)
    diff_theta = 2 * np.arccos(dot)
    return diff_theta


def quaternion_absolute_distance(q1, q2):
    """Return the absolute distance of quaternion.

    Parameters
    ----------
    q1 : list or numpy.ndarray
    q2 : list or numpy.ndarray
        [w, x, y, z] order

    Returns
    -------
    diff_theta : float
        absolute distance of q1 and q2 in radian.

    Examples
    --------
    >>> from skrobot.coordinates.math import quaternion_absolute_distance
    >>> quaternion_absolute_distance([1, 0, 0, 0], [1, 0, 0, 0])
    0.0
    >>> quaternion_absolute_distance(
            [1, 0, 0, 0],
            [0, 0.7071067811865476, 0, 0.7071067811865476])
    3.141592653589793
    >>> quaternion_absolute_distance(
            [-1, 0, 0, 0],
            [0, 0.7071067811865476, 0, 0.7071067811865476])
    """
    return quaternion_distance(q1, q2, True)


def quaternion_norm(q):
    """Return the norm of quaternion.

    Parameters
    ----------
    q : list or numpy.ndarray
        [w, x, y, z] order

    Returns
    -------
    norm_q : float
        quaternion norm of q

    Examples
    --------
    >>> from skrobot.coordinates.math import quaternion_norm
    >>> q = [1, 1, 1, 1]
    >>> quaternion_norm(q)
    2.0
    >>> q = [0, 0.7071067811865476, 0, 0.7071067811865476]
    >>> quaternion_norm(q)
    1.0
    """
    q = np.array(q)
    if q.ndim == 1:
        norm_q = np.sqrt(np.dot(q.T, q))
    elif q.ndim == 2:
        norm_q = np.sqrt(np.sum(q * q, axis=1, keepdims=True))
    else:
        raise ValueError
    return norm_q


def normalize_angle(angle):
    """Wrap angles to the range ``[-pi, pi)``.

    Parameters
    ----------
    angle : float or numpy.ndarray
        Angle(s) in radians, in any range.

    Returns
    -------
    numpy.float64 or numpy.ndarray
        The same angle(s) folded into ``[-pi, pi)``; an array keeps its shape.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import normalize_angle
    >>> float(normalize_angle(3 * np.pi / 2))
    -1.5707963267948966
    >>> normalize_angle([0.0, np.pi, -np.pi, 2 * np.pi])
    array([ 0.        , -3.14159265, -3.14159265,  0.        ])
    """
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def quaternion_normalize(q):
    """Return the normalized quaternion.

    Parameters
    ----------
    q : list or numpy.ndarray
        [w, x, y, z] order

    Returns
    -------
    normalized_q : numpy.ndarray
        normalized quaternion

    Examples
    --------
    >>> from skrobot.coordinates.math import quaternion_normalize
    >>> from skrobot.coordinates.math import quaternion_norm
    >>> q = quaternion_normalize([1, 1, 1, 1])
    >>> quaternion_norm(q)
    1.0
    """
    q = np.array(q)
    normalized_q = q / quaternion_norm(q)
    return normalized_q


def quaternion_from_axis_angle(theta, axis):
    """Return the quaternion from axis angle

    This function returns quaternion associated with counterclockwise
    rotation about the given axis by theta radians.

    Parameters
    ----------
    theta : float
        radian
    axis : list or numpy.ndarray
        length is 3. Automatically normalize in this function

    Returns
    -------
    quaternion : numpy.ndarray
        [w, x, y, z] order

    Examples
    --------
    >>> import numpy
    >>> from skrobot.coordinates.math import quaternion_from_axis_angle
    >>> quaternion_from_axis_angle(0.1, [1, 0, 0])
    array([0.99875026, 0.04997917, 0.        , 0.        ])
    >>> quaternion_from_axis_angle(numpy.pi, [1, 0, 0])
    array([6.123234e-17, 1.000000e+00, 0.000000e+00, 0.000000e+00])
    >>> quaternion_from_axis_angle(0, [1, 0, 0])
    array([1., 0., 0., 0.])
    >>> quaternion_from_axis_angle(numpy.pi, [1, 0, 1])
    array([6.12323400e-17, 7.07106781e-01, 0.00000000e+00, 7.07106781e-01])
    """
    axis = normalize_vector(axis)
    s = sin(theta / 2)
    x = axis[0] * s
    y = axis[1] * s
    z = axis[2] * s
    w = cos(theta / 2)
    return np.array([w, x, y, z], dtype=np.float64)


def rotation_vector_to_quaternion(rvec):
    """Convert rotation vector to quaternion.

    Parameters
    ----------
    rvec : list or numpy.ndarray
        vector of shape (3,)

    Returns
    -------
    q : numpy.ndarray
        quaternion in [w, x, y, z] order
    """
    rvec = np.array(rvec).reshape(-1)
    theta = np.linalg.norm(rvec)
    if theta == 0:
        return np.array([1, 0, 0, 0], dtype=np.float64)
    axis = rvec / theta
    return quaternion_from_axis_angle(theta, axis)


def axis_angle_from_quaternion(quat):
    """Converts a quaternion into the axis-angle representation.

    Parameters
    ----------
    quat : numpy.ndarray
        quaternion [w, x, y, z]

    Returns
    -------
    axis_angle : numpy.ndarray
        axis-angle representation of vector

    Examples
    --------
    >>> from skrobot.coordinates.math import axis_angle_from_quaternion
    >>> axis_angle_from_quaternion([1, 0, 0, 0])
    array([0, 0, 0])
    >>> axis_angle_from_quaternion([0, 7.07106781e-01, 0, 7.07106781e-01])
    array([2.22144147, 0.        , 2.22144147])
    """
    quat = np.array(quat, dtype=np.float64)
    x, y, z, w = quat
    sinang = y ** 2 + z ** 2 + w ** 2
    if sinang == 0:
        return np.array([0, 0, 0])
    if x < 0:
        _quat = - quat
    else:
        _quat = quat
    sinang = np.sqrt(sinang)
    f = 2.0 * np.arctan2(sinang, _quat[0]) / sinang
    return f * np.array([_quat[1], _quat[2], _quat[3]])


def axis_angle_from_matrix(rotation):
    """Converts the rotation of a matrix into axis-angle representation.

    Parameters
    ----------
    rotation : numpy.ndarray
        3x3 rotation matrix

    Returns
    -------
    axis_angle : numpy.ndarray
        axis-angle representation of vector

    Examples
    --------
    >>> import numpy
    >>> from skrobot.coordinates.math import axis_angle_from_matrix
    >>> axis_angle_from_matrix(numpy.eye(3))
    array([0, 0, 0])
    >>> axis_angle_from_matrix(
        numpy.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    array([0.        , 1.57079633, 0.        ])
    """
    return axis_angle_from_quaternion(quat_from_rotation_matrix(rotation))


def angle_between_vectors(v1, v2, normalize=True,
                          directed=True):
    """Returns the smallest angle in radians between two vectors.

    Parameters
    ----------
    v1 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    v2 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    normalize : bool
        If normalize is True, normalize v1 and v2.
    directed : bool
        If directed is `False`, the input vectors are
        interpreted as undirected axes.

    Returns
    -------
    theta : float
        smallest angle between v1 and v2.
    """
    if normalize:
        v1 = normalize_vector(v1)
        v2 = normalize_vector(v2)
    dot = np.dot(v1, v2)
    return np.arccos(np.clip(dot if directed else np.fabs(dot), -1.0, 1.0))


def counter_clockwise_angle_between_vectors(v1, v2, normal_vector=None):
    """Returns the counter clockwise angle in radians between two vectors.

    Parameters
    ----------
    v1 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    v2 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    normal_vector : numpy.ndarray, list[float] or tuple(float) or None
        Base plane's normal vector. It does not have to be of unit length.
        If None, use the normalized cross product of v1 and v2.

    Returns
    -------
    theta : float
        counter clockwise angle between v1 and v2.
        Return values in [0 radian, 2 * np.pi radian].
    """
    if normal_vector is None:
        normal_vector = np.cross(v1, v2)
    normal_vector = normalize_vector(normal_vector)
    # https://stackoverflow.com/questions/14066933/direct-way-of-computing-clockwise-angle-between-2-vectors  # NOQA
    det = triple_product(normal_vector, v1, v2)
    dot = np.dot(v1, v2)
    angle = np.arctan2(-det, -dot) + np.pi
    if np.isclose(angle, 2 * np.pi):
        angle = 0.0
    return angle


def clockwise_angle_between_vectors(v1, v2, normal_vector=None):
    """Returns the clockwise angle in radians between two vectors.

    Parameters
    ----------
    v1 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    v2 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    normal_vector : numpy.ndarray, list[float] or tuple(float) or None
        Base plane's normal vector. It does not have to be of unit length.
        If None, use the normalized cross product of v1 and v2.

    Returns
    -------
    theta : float
        clockwise angle between v1 and v2.
        Return values in [0 radian, 2 * np.pi radian].
    """
    if normal_vector is None:
        normal_vector = np.cross(v1, v2)
    normal_vector = - normalize_vector(normal_vector)
    det = triple_product(normal_vector, v1, v2)
    dot = np.dot(v1, v2)
    angle = np.arctan2(-det, -dot) + np.pi
    if np.isclose(angle, 2 * np.pi):
        angle = 0.0
    return angle


def is_parallel_two_vectors(v1, v2):
    """Return if Two Vectors Are Parallel or not.

    Parameters
    ----------
    v1 : numpy.ndarray, list[float] or tuple(float)
        input vector.
    v2 : numpy.ndarray, list[float] or tuple(float)
        input vector.

    Returns
    -------
    parallel : bool
        parallel or not.
    """
    return np.all(np.cross(v1, v2) == 0.0)


def random_rotation():
    """Generates a random 3x3 rotation matrix.

    Returns
    -------
    rot : numpy.ndarray
        randomly generated 3x3 rotation matrix

    Examples
    --------
    >>> from skrobot.coordinates.math import random_rotation
    >>> random_rotation()
    array([[-0.00933428, -0.90465681, -0.42603865],
          [-0.50305571, -0.36396787,  0.78387648],
          [-0.86420358,  0.2216381 , -0.4516954 ]])
    >>> random_rotation()
    array([[-0.6549113 ,  0.09499001, -0.749712  ],
          [-0.47962794, -0.81889635,  0.31522342],
          [-0.58399334,  0.5660262 ,  0.58186434]])
    """
    rot = quaternion2matrix(random_quaternion())
    return rot


def random_translation():
    """Generates a random translation vector.

    Returns
    -------
    translation : numpy.ndarray
        A 3-entry random translation vector.

    Examples
    --------
    >>> from skrobot.coordinates.math import random_translation
    >>> random_translation()
    array([0.03299473, 0.81481471, 0.57782565])
    >>> random_translation()
    array([0.10835455, 0.46549158, 0.73277675])
    """
    return np.random.rand(3)


def random_quaternion():
    """Generate uniform random unit quaternion.

    Returns
    -------
    quaternion : numpy.ndarray
        generated random unit quaternion [w, x, y, z]

    Examples
    --------
    >>> from skrobot.coordinates.math import random_quaternion
    >>> random_quaternion()
    array([-0.02156994,  0.5404561 , -0.72781116, -0.42158374])
    >>> random_quaternion()
    array([-0.47302116,  0.020306  , -0.37539238,  0.79681818])
    >>> from skrobot.coordinates.math import quaternion_norm
    >>> q = random_quaternion()
    >>> numpy.allclose(1.0, quaternion_norm(q))
    True
    >>> q.shape
    (4,)
    """
    rand = np.random.rand(3)
    r1 = np.sqrt(1.0 - rand[0])
    r2 = np.sqrt(rand[0])
    pi2 = np.pi * 2.0
    t1 = pi2 * rand[1]
    t2 = pi2 * rand[2]
    return np.array((cos(t2) * r2,
                     sin(t1) * r1,
                     cos(t1) * r1,
                     sin(t2) * r2),
                    dtype=np.float64)


def make_matrix(r, c):
    """Wrapper of numpy array.

    Parameters
    ----------
    r : int
        row of matrix
    c : int
        column of matrix

    Returns
    -------
    np.zeros((r, c), 'f') : numpy.ndarray
        matrix
    """
    return np.zeros((r, c), 'f')


def invert_yaw_pitch_roll(yaw=0.0, pitch=0.0, roll=0.0):
    """Calculate the inverse of yaw-pitch-roll Euler angles.

    This function computes the inverse transformation of a rotation specified
    by yaw-pitch-roll angles. When used with rpy_matrix(), it produces
    results compatible with the matrix inversion.

    Parameters
    ----------
    yaw : float
        Rotation angle around Z-axis in radians
    pitch : float
        Rotation angle around Y-axis in radians
    roll : float
        Rotation angle around X-axis in radians

    Returns
    -------
    yaw_inv : float
        Inverse yaw angle in radians
    pitch_inv : float
        Inverse pitch angle in radians
    roll_inv : float
        Inverse roll angle in radians

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import invert_yaw_pitch_roll
    >>> yaw, pitch, roll = np.pi/4, np.pi/6, np.pi/3
    >>> yaw_inv, pitch_inv, roll_inv = invert_yaw_pitch_roll(yaw, pitch, roll)
    """
    from scipy.spatial.transform import Rotation
    # Create rotation matrix using rpy_matrix convention for consistency
    R_original = rpy_matrix(yaw, pitch, roll)
    # Convert to SciPy Rotation object and invert
    R_inv = Rotation.from_matrix(R_original).inv()
    # Get inverse rotation matrix and extract rpy angles
    R_inv_matrix = R_inv.as_matrix()

    # Extract rpy angles from the inverse matrix (same logic as rpy_angle)
    if np.sqrt(R_inv_matrix[1, 0] ** 2 + R_inv_matrix[0, 0] ** 2) < _EPS:
        a = 0.0
    else:
        a = np.arctan2(R_inv_matrix[1, 0], R_inv_matrix[0, 0])
    sa = np.sin(a)
    ca = np.cos(a)
    b = np.arctan2(-R_inv_matrix[2, 0], ca * R_inv_matrix[0, 0] + sa * R_inv_matrix[1, 0])
    c = np.arctan2(sa * R_inv_matrix[0, 2] - ca * R_inv_matrix[1, 2],
                    -sa * R_inv_matrix[0, 1] + ca * R_inv_matrix[1, 1])

    return a, b, c


def look_at_rotation(camera_pos, target=None, up=None, return_matrix=True):
    """Compute rotation for a camera looking at a target point.

    This function computes the rotation that orients a camera (or any object)
    to look at a target point. Uses OpenCV camera convention where:
    - Camera looks along +Z axis
    - X axis points right
    - Y axis points down

    Parameters
    ----------
    camera_pos : numpy.ndarray or list
        Camera position in world frame (3,).
    target : numpy.ndarray or list, optional
        Target point to look at in world frame (3,).
        Default is origin [0, 0, 0].
    up : numpy.ndarray or list, optional
        World up vector (3,). Default is [0, 0, 1] (Z-up world).
    return_matrix : bool, optional
        If True (default), return 3x3 rotation matrix.
        If False, return axis-angle vector (3,).

    Returns
    -------
    rotation : numpy.ndarray
        Rotation matrix (3, 3) if return_matrix=True,
        otherwise axis-angle vector (3,).

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import look_at_rotation
    >>> R = look_at_rotation([1, 0, 0], [0, 0, 0])  # Camera at X=1, looking at origin
    >>> R.shape
    (3, 3)
    >>> aa = look_at_rotation([1, 0, 0], [0, 0, 0], return_matrix=False)
    >>> aa.shape
    (3,)
    """
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    if target is None:
        target = np.zeros(3)
    else:
        target = np.asarray(target, dtype=np.float64)

    if up is None:
        up = np.array([0.0, 0.0, 1.0])
    else:
        up = np.asarray(up, dtype=np.float64)

    # Direction from camera to target (where camera should look)
    look_dir = target - camera_pos
    look_norm = np.linalg.norm(look_dir)
    if look_norm < 1e-8:
        # Camera and target at same position, return identity
        if return_matrix:
            return np.eye(3)
        return np.zeros(3)
    look_dir = look_dir / look_norm

    # For OpenCV convention: camera looks along +Z, so R[2, :] = look_dir
    cam_z = look_dir

    # Camera X axis (right) = look_dir × up (for right-hand system)
    cam_x = np.cross(cam_z, up)
    cam_x_norm = np.linalg.norm(cam_x)
    if cam_x_norm < _EPS:
        # up is parallel to the view direction, so it cannot pin down the
        # roll. Only then fall back to an up that can: a tolerance on the
        # angle here would silently discard the caller's up.
        for fallback_up in (np.array([0.0, 1.0, 0.0]),
                            np.array([1.0, 0.0, 0.0])):
            cam_x = np.cross(cam_z, fallback_up)
            cam_x_norm = np.linalg.norm(cam_x)
            if cam_x_norm >= _EPS:
                break
    cam_x = cam_x / cam_x_norm

    # Camera Y axis (down in OpenCV) = cam_z × cam_x
    cam_y = np.cross(cam_z, cam_x)

    # R's rows are camera axes in world coordinates
    R = np.vstack([cam_x, cam_y, cam_z])

    if return_matrix:
        return R
    return rotation_matrix_to_axis_angle_vector(R)


def rotation_matrix_from_vectors(a, b):
    """Return the 3x3 rotation matrix that rotates direction ``a`` onto ``b``.

    Computes the shortest-arc rotation about the axis ``a x b``.  The inputs
    need not be unit vectors; only their directions matter.  Degenerate
    directions are handled explicitly instead of producing ``nan``:

    - ``a`` parallel to ``b``      -> identity
    - ``a`` anti-parallel to ``b`` -> a 180 deg rotation about an arbitrary
      axis perpendicular to ``a``

    Parameters
    ----------
    a : list or tuple or numpy.ndarray
        source direction, shape (3,), nonzero.
    b : list or tuple or numpy.ndarray
        target direction, shape (3,), nonzero.

    Returns
    -------
    matrix : numpy.ndarray
        3x3 rotation matrix ``R`` such that
        ``R.dot(a / norm(a))`` equals ``b / norm(b)``.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rotation_matrix_from_vectors
    >>> R = rotation_matrix_from_vectors([1, 0, 0], [0, 1, 0])
    >>> np.allclose(R.dot([1, 0, 0]), [0, 1, 0])
    True
    """
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    # pre-scale by the largest component so denormal (or huge) inputs
    # survive normalization instead of underflowing to nan
    scale_a = np.max(np.abs(a))
    scale_b = np.max(np.abs(b))
    if scale_a == 0.0 or scale_b == 0.0:
        raise ValueError(
            'rotation_matrix_from_vectors needs nonzero directions, '
            f'got a={a.tolist()}, b={b.tolist()}')
    a = normalize_vector(a / scale_a)
    b = normalize_vector(b / scale_b)
    axis = np.cross(a, b)
    axis_norm = np.linalg.norm(axis)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if axis_norm < 1e-12:
        if dot > 0.0:  # already aligned
            return np.eye(3)
        # anti-parallel: rotate 180 deg about any axis perpendicular to a
        perp = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(perp) < 1e-12:
            perp = np.cross(a, np.array([0.0, 1.0, 0.0]))
        return rotation_matrix(pi, normalize_vector(perp))
    return rotation_matrix(acos(dot), axis / axis_norm,
                           skip_normalization=True)


def quaternion_from_vectors(a, b):
    """Return the ``[w, x, y, z]`` quaternion rotating ``a`` onto ``b``.

    Shortest-arc rotation; see :func:`rotation_matrix_from_vectors` for the
    degenerate-direction handling.

    Parameters
    ----------
    a : list or tuple or numpy.ndarray
        source direction, shape (3,), nonzero.
    b : list or tuple or numpy.ndarray
        target direction, shape (3,), nonzero.

    Returns
    -------
    quaternion : numpy.ndarray
        quaternion ``[w, x, y, z]``.
    """
    return matrix2quaternion(rotation_matrix_from_vectors(a, b))


def orthonormalize_rotation_matrix(matrix):
    """Return the rotation matrix closest to the given matrix.

    Projects an approximately-orthogonal matrix back onto SO(3) by
    solving the orthogonal Procrustes problem: with the singular value
    decomposition ``M = U S V^T``, the rotation closest to ``M`` in the
    Frobenius norm is ``U V^T``.  When ``U V^T`` is a reflection
    (determinant -1), the singular vector of the smallest singular value
    is flipped so the result always has determinant +1.

    Useful to repair rotation matrices that drifted away from
    orthogonality — e.g. through long chains of matrix products or
    matrices imported from external CAD/robot APIs — before handing them
    to functions that validate their input, such as
    :func:`matrix2quaternion` or :class:`~skrobot.coordinates.Coordinates`.

    Parameters
    ----------
    matrix : list or numpy.ndarray
        rotation-like matrix of shape ``(3, 3)``, or a batch of them
        with shape ``(..., 3, 3)``.

    Returns
    -------
    rotation : numpy.ndarray
        closest rotation matrix (or batch of matrices), same shape as
        the input, with determinant +1.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import orthonormalize_rotation_matrix
    >>> noisy = np.eye(3) + 1e-4 * np.random.rand(3, 3)
    >>> fixed = orthonormalize_rotation_matrix(noisy)
    >>> np.allclose(fixed.T @ fixed, np.eye(3))
    True
    >>> np.isclose(np.linalg.det(fixed), 1.0)
    True
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim < 2 or m.shape[-2:] != (3, 3):
        raise ValueError(
            'matrix must have shape (3, 3) or (..., 3, 3), '
            'got {}'.format(m.shape))
    u, _, vt = np.linalg.svd(m)
    rotation = np.matmul(u, vt)
    # A negative determinant means the nearest orthogonal matrix is a
    # reflection.  The nearest proper rotation is obtained by flipping
    # the column of U paired with the smallest singular value (the last
    # one; numpy returns singular values in descending order).
    det = np.linalg.det(rotation)
    if m.ndim == 2:
        if det < 0:
            u[:, 2] = -u[:, 2]
            rotation = np.matmul(u, vt)
    else:
        negative = det < 0
        if np.any(negative):
            u[negative, :, 2] = -u[negative, :, 2]
            rotation = np.matmul(u, vt)
    return rotation


def matrix2xyzrpy(matrix):
    """Split a 4x4 homogeneous transform into translation and roll-pitch-yaw.

    ``rpy`` uses the URDF convention (extrinsic X-Y-Z, ``R = Rz @ Ry @ Rx``),
    matching :func:`matrix2rpy` and :func:`xyzrpy2matrix`.

    Parameters
    ----------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.

    Returns
    -------
    xyz : numpy.ndarray
        translation, shape (3,).
    rpy : numpy.ndarray
        ``[roll, pitch, yaw]`` in radians.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import matrix2xyzrpy, xyzrpy2matrix
    >>> T = xyzrpy2matrix([1, 2, 3], [0.1, 0.2, 0.3])
    >>> xyz, rpy = matrix2xyzrpy(T)
    >>> np.allclose(xyz, [1, 2, 3]) and np.allclose(rpy, [0.1, 0.2, 0.3])
    True
    """
    matrix = np.array(matrix, dtype=np.float64)
    return matrix[:3, 3].copy(), matrix2rpy(matrix[:3, :3])


def xyzrpy2matrix(xyz, rpy):
    """Build a 4x4 homogeneous transform from translation and roll-pitch-yaw.

    Inverse of :func:`matrix2xyzrpy`; ``rpy`` is the URDF convention
    (``R = Rz @ Ry @ Rx``).

    Parameters
    ----------
    xyz : list or tuple or numpy.ndarray
        translation, shape (3,).
    rpy : list or tuple or numpy.ndarray
        ``[roll, pitch, yaw]`` in radians.

    Returns
    -------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.
    """
    roll, pitch, yaw = rpy
    matrix = np.eye(4)
    matrix[:3, :3] = rpy2matrix(roll, pitch, yaw)
    matrix[:3, 3] = np.array(xyz, dtype=np.float64)
    return matrix


def matrix2translation_quaternion_wxyz(matrix):
    """Split a 4x4 homogeneous transform into translation and quaternion.

    Same split as :func:`matrix2xyzrpy`, but the rotation is returned as a
    quaternion in ``[w, x, y, z]`` order (the convention of
    :func:`matrix2quaternion`, and the one MuJoCo/MJCF uses). Use
    :func:`matrix2translation_quaternion_xyzw` for the ``[x, y, z, w]`` order
    used by ROS and SciPy.

    Parameters
    ----------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.

    Returns
    -------
    translation : numpy.ndarray
        translation, shape (3,).
    quaternion : numpy.ndarray
        quaternion ``[w, x, y, z]``, shape (4,).

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import matrix2translation_quaternion_wxyz
    >>> from skrobot.coordinates.math import xyzrpy2matrix
    >>> T = xyzrpy2matrix([1, 2, 3], [0, 0, 0])
    >>> translation, quaternion = matrix2translation_quaternion_wxyz(T)
    >>> np.allclose(translation, [1, 2, 3])
    True
    >>> np.allclose(quaternion, [1, 0, 0, 0])
    True
    """
    matrix = np.array(matrix, dtype=np.float64)
    return matrix[:3, 3].copy(), matrix2quaternion(matrix[:3, :3])


def matrix2translation_quaternion_xyzw(matrix):
    """Split a 4x4 homogeneous transform into translation and quaternion.

    Same as :func:`matrix2translation_quaternion_wxyz`, but the quaternion is
    returned in ``[x, y, z, w]`` order (the convention used by ROS and SciPy).

    Parameters
    ----------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.

    Returns
    -------
    translation : numpy.ndarray
        translation, shape (3,).
    quaternion : numpy.ndarray
        quaternion ``[x, y, z, w]``, shape (4,).

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import matrix2translation_quaternion_xyzw
    >>> from skrobot.coordinates.math import xyzrpy2matrix
    >>> T = xyzrpy2matrix([1, 2, 3], [0, 0, 0])
    >>> translation, quaternion = matrix2translation_quaternion_xyzw(T)
    >>> np.allclose(translation, [1, 2, 3])
    True
    >>> np.allclose(quaternion, [0, 0, 0, 1])
    True
    """
    translation, quaternion = matrix2translation_quaternion_wxyz(matrix)
    return translation, wxyz2xyzw(quaternion)


def rotation_translation2matrix(rotation, translation):
    """Compose a 4x4 homogeneous transform from rotation and translation.

    Inverse of :func:`matrix2rotation_translation`.

    Parameters
    ----------
    rotation : list or tuple or numpy.ndarray
        3x3 rotation matrix.
    translation : list or tuple or numpy.ndarray
        translation, shape (3,).

    Returns
    -------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.

    Examples
    --------
    >>> import numpy as np
    >>> from skrobot.coordinates.math import rotation_translation2matrix
    >>> rotation_translation2matrix(np.eye(3), [1.0, 2.0, 3.0])
    array([[1., 0., 0., 1.],
           [0., 1., 0., 2.],
           [0., 0., 1., 3.],
           [0., 0., 0., 1.]])
    """
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(rotation, dtype=np.float64)
    matrix[:3, 3] = np.array(translation, dtype=np.float64)
    return matrix


def matrix2rotation_translation(matrix):
    """Split a 4x4 homogeneous transform into rotation and translation.

    Inverse of :func:`rotation_translation2matrix`.

    Parameters
    ----------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.

    Returns
    -------
    rotation : numpy.ndarray
        3x3 rotation matrix (a copy).
    translation : numpy.ndarray
        translation, shape (3,) (a copy).
    """
    matrix = np.array(matrix, dtype=np.float64)
    return matrix[:3, :3], matrix[:3, 3]


def transform_point(matrix, point):
    """Apply a 4x4 homogeneous transform to a 3D point.

    Parameters
    ----------
    matrix : numpy.ndarray
        4x4 homogeneous transformation matrix.
    point : list or tuple or numpy.ndarray
        point, shape (3,).

    Returns
    -------
    point : numpy.ndarray
        transformed point, shape (3,).
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    return matrix[:3, :3] @ point + matrix[:3, 3]


def matrix_relative(parent, child):
    """Express one homogeneous transform relative to another.

    Returns ``inv(parent) @ child`` -- the pose of ``child`` seen from the
    ``parent`` frame, where both are 4x4 matrices in a common frame.  The
    inverse is built from the rotation transpose + translation (assuming a
    rigid transform), so no general ``np.linalg.inv`` on the 4x4 is needed.

    Parameters
    ----------
    parent : numpy.ndarray
        4x4 homogeneous transform of the reference frame.
    child : numpy.ndarray
        4x4 homogeneous transform to re-express.

    Returns
    -------
    matrix : numpy.ndarray
        4x4 homogeneous transform of ``child`` in ``parent``'s frame.
    """
    parent = np.array(parent, dtype=np.float64)
    child = np.array(child, dtype=np.float64)
    rot = parent[:3, :3]
    inv = np.eye(4)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -rot.T.dot(parent[:3, 3])
    return inv.dot(child)


inverse_rodrigues = rotation_angle
quat_from_rotation_matrix = matrix2quaternion
rotation_geodesic_distance = rotation_distance
quat_from_rpy = rpy2quaternion
rotation_matrix_from_quat = quaternion2matrix
rpy_from_quat = quaternion2rpy
rvec_to_quaternion = rotation_vector_to_quaternion

# clockwise angle
ccw_angle_between_vectors = counter_clockwise_angle_between_vectors
cw_angle_between_vectors = clockwise_angle_between_vectors

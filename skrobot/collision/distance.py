"""Backend-agnostic collision distance functions.

This module provides differentiable distance computation between collision
geometry primitives. All functions support both NumPy and JAX backends
through the `xp` parameter.

Example
-------
>>> from skrobot.collision import Sphere, Capsule, collision_distance
>>> import numpy as np
>>> s1 = Sphere(center=np.array([0.0, 0.0, 0.0]), radius=0.5)
>>> s2 = Sphere(center=np.array([2.0, 0.0, 0.0]), radius=0.5)
>>> dist = collision_distance(s1, s2)  # returns 1.0
"""

import numpy as np

from skrobot.collision.geometry import Box
from skrobot.collision.geometry import Capsule
from skrobot.collision.geometry import HalfSpace
from skrobot.collision.geometry import Sphere


def sphere_sphere_distance(s1, s2, xp=np):
    """Compute signed distance between two spheres.

    Parameters
    ----------
    s1 : Sphere
        First sphere.
    s2 : Sphere
        Second sphere.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = separation, negative = penetration.
    """
    diff = s1.center - s2.center
    dist = xp.sqrt(xp.sum(diff ** 2, axis=-1) + 1e-10)
    return dist - s1.radius - s2.radius


def capsule_capsule_distance(c1, c2, xp=np):
    """Compute signed distance between two capsules.

    A capsule is defined by a line segment (p1 to p2) and a radius.

    Parameters
    ----------
    c1 : Capsule
        First capsule.
    c2 : Capsule
        Second capsule.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance between capsules.
    """
    p1, q1, r1 = c1.p1, c1.p2, c1.radius
    p2, q2, r2 = c2.p1, c2.p2, c2.radius

    # Line segment to line segment distance
    d1 = q1 - p1  # Direction of segment 1
    d2 = q2 - p2  # Direction of segment 2
    r = p1 - p2

    a = xp.sum(d1 * d1, axis=-1) + 1e-10  # |d1|^2
    e = xp.sum(d2 * d2, axis=-1) + 1e-10  # |d2|^2
    f = xp.sum(d2 * r, axis=-1)

    b = xp.sum(d1 * d2, axis=-1)
    c = xp.sum(d1 * r, axis=-1)

    denom = a * e - b * b + 1e-10

    # Compute s and t parameters
    s = xp.clip((b * f - c * e) / denom, 0.0, 1.0)
    t = xp.clip((b * s + f) / e, 0.0, 1.0)

    # Recompute s based on clamped t
    s = xp.clip((b * t - c) / a, 0.0, 1.0)

    # Closest points on segments
    closest1 = p1 + s[..., None] * d1
    closest2 = p2 + t[..., None] * d2

    # Distance between closest points
    diff = closest1 - closest2
    dist = xp.sqrt(xp.sum(diff ** 2, axis=-1) + 1e-10)

    return dist - r1 - r2


def sphere_capsule_distance(sphere, capsule, xp=np):
    """Compute signed distance between sphere and capsule.

    Parameters
    ----------
    sphere : Sphere
        Sphere geometry.
    capsule : Capsule
        Capsule geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = separated, negative = penetrating.
    """
    # Find closest point on capsule segment to sphere center
    segment = capsule.p2 - capsule.p1
    segment_len_sq = xp.sum(segment ** 2, axis=-1, keepdims=True) + 1e-10

    # Project sphere center onto segment
    t = xp.sum((sphere.center - capsule.p1) * segment,
               axis=-1, keepdims=True) / segment_len_sq
    t = xp.clip(t, 0.0, 1.0)

    # Closest point on segment
    closest = capsule.p1 + t * segment

    # Distance from sphere center to closest point on capsule axis
    diff = sphere.center - closest
    dist = xp.sqrt(xp.sum(diff ** 2, axis=-1) + 1e-10)

    return dist - sphere.radius - capsule.radius


def _box_signed_distance(points, half_extents, xp):
    """Signed distance of points in the box frame to the box surface."""
    q = xp.abs(points) - half_extents
    outside = xp.sqrt(xp.sum(xp.maximum(q, 0.0) ** 2, axis=-1) + 1e-10)
    inside = xp.max(q, axis=-1)
    return xp.where(inside > 0.0, outside, inside)


def _segment_box_distance(p1, p2, half_extents, xp):
    """Minimum of the box signed distance along a segment in the box frame.

    The signed distance to a box is convex, so its minimum along the segment
    is at one of a few parameters which can be computed directly: the ends,
    where the segment crosses a face plane, where two face distances are
    equal (inside the box), or where the distance to the faces, edges or
    corners is stationary (outside the box).
    """
    p1, p2, half_extents = xp.broadcast_arrays(p1, p2, half_extents)
    direction = p2 - p1

    def safe_ratio(num, den):
        nonzero = xp.abs(den) > 1e-12
        return xp.where(nonzero, num / xp.where(nonzero, den, 1.0), 0.0)

    # The six face distances are offset + t * slope.
    offset = xp.concatenate([p1 - half_extents, -p1 - half_extents], axis=-1)
    slope = xp.concatenate([direction, -direction], axis=-1)
    crossings = xp.clip(safe_ratio(-offset, slope), 0.0, 1.0)

    first, second = np.triu_indices(6, 1)
    ties = safe_ratio(offset[..., first] - offset[..., second],
                      slope[..., second] - slope[..., first])

    # Between two crossings the same faces are in front of the point, so the
    # squared distance outside of the box is a quadratic there.
    ends = xp.sort(xp.concatenate(
        [xp.zeros_like(p1[..., :1]), crossings,
         xp.ones_like(p1[..., :1])], axis=-1), axis=-1)
    lower = ends[..., :-1]
    upper = ends[..., 1:]
    middle = 0.5 * (lower + upper)
    active = (offset[..., None, :]
              + middle[..., None] * slope[..., None, :]) > 0.0
    num = xp.sum(xp.where(active, (offset * slope)[..., None, :], 0.0),
                 axis=-1)
    den = xp.sum(xp.where(active, (slope ** 2)[..., None, :], 0.0), axis=-1)
    stationary = xp.clip(safe_ratio(-num, den), lower, upper)

    t = xp.clip(xp.concatenate([ends, ties, stationary], axis=-1), 0.0, 1.0)
    points = p1[..., None, :] + t[..., None] * direction[..., None, :]
    return xp.min(_box_signed_distance(
        points, half_extents[..., None, :], xp), axis=-1)


def sphere_box_distance(sphere, box, xp=np):
    """Compute signed distance between sphere and box.

    Parameters
    ----------
    sphere : Sphere
        Sphere geometry.
    box : Box
        Box geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = separated, negative = penetrating.
    """
    # Transform sphere center to box's local frame
    local_center = sphere.center - box.center
    if box.rotation is not None:
        # Apply inverse rotation (transpose for rotation matrix)
        local_center = xp.einsum('...ij,...j->...i',
                                 xp.swapaxes(box.rotation, -1, -2),
                                 local_center)

    return _box_signed_distance(
        local_center, box.half_extents, xp) - sphere.radius


def capsule_box_distance(capsule, box, xp=np):
    """Compute signed distance between capsule and box.

    The closest point of the capsule axis is found exactly.

    Parameters
    ----------
    capsule : Capsule
        Capsule geometry.
    box : Box
        Box geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = separated, negative = penetrating.
    """
    # Transform capsule endpoints to box's local frame
    p1_local = capsule.p1 - box.center
    p2_local = capsule.p2 - box.center
    if box.rotation is not None:
        rot_inv = xp.swapaxes(box.rotation, -1, -2)
        p1_local = xp.einsum('...ij,...j->...i', rot_inv, p1_local)
        p2_local = xp.einsum('...ij,...j->...i', rot_inv, p2_local)

    return _segment_box_distance(
        p1_local, p2_local, box.half_extents, xp) - capsule.radius


def sphere_halfspace_distance(sphere, halfspace, xp=np):
    """Compute signed distance from sphere to halfspace (plane).

    Parameters
    ----------
    sphere : Sphere
        Sphere geometry.
    halfspace : HalfSpace
        Halfspace geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = sphere above plane.
    """
    # Distance from sphere center to plane
    to_center = sphere.center - halfspace.point
    plane_dist = xp.sum(to_center * halfspace.normal, axis=-1)

    return plane_dist - sphere.radius


def capsule_halfspace_distance(capsule, halfspace, xp=np):
    """Compute signed distance from capsule to halfspace (plane).

    Parameters
    ----------
    capsule : Capsule
        Capsule geometry.
    halfspace : HalfSpace
        Halfspace geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = capsule above plane.
    """
    # Create temporary spheres at capsule endpoints
    s1 = Sphere(center=capsule.p1, radius=capsule.radius)
    s2 = Sphere(center=capsule.p2, radius=capsule.radius)

    # Distance from each endpoint (as sphere) to plane
    dist1 = sphere_halfspace_distance(s1, halfspace, xp)
    dist2 = sphere_halfspace_distance(s2, halfspace, xp)

    return xp.minimum(dist1, dist2)


def box_halfspace_distance(box, halfspace, xp=np):
    """Compute signed distance from box to halfspace (plane).

    Parameters
    ----------
    box : Box
        Box geometry.
    halfspace : HalfSpace
        Halfspace geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = box above plane.
    """
    # Get rotation matrix (identity if None)
    if box.rotation is None:
        rotation = xp.eye(3)
    else:
        rotation = box.rotation

    # Signs for the 8 corners
    signs = xp.array([
        [-1, -1, -1],
        [-1, -1, +1],
        [-1, +1, -1],
        [-1, +1, +1],
        [+1, -1, -1],
        [+1, -1, +1],
        [+1, +1, -1],
        [+1, +1, +1],
    ])  # (8, 3)

    # Corners in local frame
    corners_local = box.half_extents[..., None, :] * signs  # (..., 8, 3)

    # Transform to world frame
    corners_world = xp.einsum('...ij,...kj->...ki', rotation, corners_local)
    corners_world = corners_world + box.center[..., None, :]  # (..., 8, 3)

    # Compute distance from each corner to plane
    to_corners = corners_world - halfspace.point[..., None, :]  # (..., 8, 3)
    corner_dists = xp.sum(to_corners * halfspace.normal[..., None, :],
                          axis=-1)  # (..., 8)

    # Return minimum distance (most penetrating corner)
    return xp.min(corner_dists, axis=-1)


def collision_distance(geom1, geom2, xp=np):
    """Compute signed distance between two collision geometries.

    Automatically dispatches to the appropriate distance function based
    on geometry types.

    Parameters
    ----------
    geom1 : CollisionGeometry
        First geometry.
    geom2 : CollisionGeometry
        Second geometry.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Signed distance. Positive = separated, negative = penetrating.

    Raises
    ------
    NotImplementedError
        If the geometry pair is not supported.
    """
    # Normalize order for symmetric pairs
    type1, type2 = type(geom1).__name__, type(geom2).__name__

    # Sphere-Sphere
    if isinstance(geom1, Sphere) and isinstance(geom2, Sphere):
        return sphere_sphere_distance(geom1, geom2, xp)

    # Capsule-Capsule
    if isinstance(geom1, Capsule) and isinstance(geom2, Capsule):
        return capsule_capsule_distance(geom1, geom2, xp)

    # Sphere-Capsule
    if isinstance(geom1, Sphere) and isinstance(geom2, Capsule):
        return sphere_capsule_distance(geom1, geom2, xp)
    if isinstance(geom1, Capsule) and isinstance(geom2, Sphere):
        return sphere_capsule_distance(geom2, geom1, xp)

    # Sphere-Box
    if isinstance(geom1, Sphere) and isinstance(geom2, Box):
        return sphere_box_distance(geom1, geom2, xp)
    if isinstance(geom1, Box) and isinstance(geom2, Sphere):
        return sphere_box_distance(geom2, geom1, xp)

    # Capsule-Box
    if isinstance(geom1, Capsule) and isinstance(geom2, Box):
        return capsule_box_distance(geom1, geom2, xp)
    if isinstance(geom1, Box) and isinstance(geom2, Capsule):
        return capsule_box_distance(geom2, geom1, xp)

    # Sphere-HalfSpace
    if isinstance(geom1, Sphere) and isinstance(geom2, HalfSpace):
        return sphere_halfspace_distance(geom1, geom2, xp)
    if isinstance(geom1, HalfSpace) and isinstance(geom2, Sphere):
        return sphere_halfspace_distance(geom2, geom1, xp)

    # Capsule-HalfSpace
    if isinstance(geom1, Capsule) and isinstance(geom2, HalfSpace):
        return capsule_halfspace_distance(geom1, geom2, xp)
    if isinstance(geom1, HalfSpace) and isinstance(geom2, Capsule):
        return capsule_halfspace_distance(geom2, geom1, xp)

    # Box-HalfSpace
    if isinstance(geom1, Box) and isinstance(geom2, HalfSpace):
        return box_halfspace_distance(geom1, geom2, xp)
    if isinstance(geom1, HalfSpace) and isinstance(geom2, Box):
        return box_halfspace_distance(geom2, geom1, xp)

    raise NotImplementedError(
        f"Distance computation not implemented for {type1}-{type2} pair"
    )


def colldist_from_sdf(dist, activation_dist, xp=np):
    """Convert signed distance to collision cost (smooth activation).

    Based on https://arxiv.org/pdf/2310.17274

    This function provides a smooth, differentiable cost that:
    - Is zero when distance > activation_dist
    - Increases quadratically as distance approaches activation_dist
    - Increases linearly for penetration (negative distance)

    Parameters
    ----------
    dist : array
        Signed distances. Positive = separation, negative = penetration.
    activation_dist : float
        Distance threshold for cost activation.
    xp : module
        Array module (numpy or jax.numpy).

    Returns
    -------
    array
        Collision cost values (<= 0).
    """
    dist = xp.minimum(dist, activation_dist)
    dist = xp.where(
        dist < 0,
        dist - 0.5 * activation_dist,
        -0.5 / (activation_dist + 1e-6) * (dist - activation_dist) ** 2,
    )
    dist = xp.minimum(dist, 0.0)
    return dist

"""Mesh collision queries with a cached BVH per mesh.

``trimesh.collision.CollisionManager.in_collision_single`` and
``min_distance_single`` build new FCL geometry of the query mesh on every
call.  For a mesh with a few thousand triangles the BVH build takes tens
of milliseconds while the query itself takes tens of microseconds, so
checking one rigid part (a held object, a gripper, a tool) at many poses
against a static environment is dominated by rebuilding the same tree.

This module builds the BVH of each mesh once, keeps it in a cache, and
moves a part by changing only the FCL transform:

- :func:`cached_bvh` returns the cached ``fcl.BVHModel`` of a mesh.
- :func:`mesh_pair_distance` is the minimum distance between two posed
  meshes, with a collision check first (FCL's distance query can abort the
  process on some overlapping pairs; overlapping meshes are in contact
  anyway, so 0.0 is returned without calling it).
- :class:`MeshCollisionScene` holds named, posed obstacles in a broadphase
  tree and answers collision / distance queries for a posed mesh, plus a
  translational sweep (:meth:`MeshCollisionScene.max_translation`) that
  reports how far a mesh can move along a direction before hitting the
  scene.

Every mesh, convex or not, becomes an ``fcl.BVHModel`` of its triangles.
Unlike ``CollisionManager``, which uses ``fcl.Convex`` for convex meshes,
this keeps distances exact: FCL's GJK distance between two ``fcl.Convex``
shapes can overestimate for axis-aligned configurations (for two boxes
0.4 m apart it reports 0.587 m depending on the argument order), and an
overestimate would let :meth:`MeshCollisionScene.max_translation` step
through an obstacle.  The cost is that meshes are surfaces, not solids: a
part entirely inside an obstacle without touching its triangles is not
reported as colliding.

Cache
-----
Entries are keyed by ``id(mesh)`` and hold only a weak reference to the
mesh, so the cache never keeps a mesh alive and an entry is dropped as
soon as its mesh is garbage collected (before the id can be reused).  Each
entry also records the content hashes of ``mesh.vertices`` and
``mesh.faces`` (trimesh tracks in-place edits of these arrays and caches
the hash until they change), so a mesh whose geometry is modified gets a
new BVH on its next query instead of a stale one.

Needs the optional ``python-fcl`` package (``pip install python-fcl``) on
top of trimesh.
"""

from __future__ import annotations

import weakref

import numpy as np

from skrobot.coordinates import Coordinates


# id(mesh) -> _CacheEntry
_BVH_CACHE = {}


def _import_fcl():
    # A plain import is a dict lookup once fcl is loaded, which matters
    # because this runs on every query.
    try:
        import fcl
    except ImportError:
        raise RuntimeError(
            "mesh collision queries need the optional 'python-fcl' "
            'package -- install it with: pip install python-fcl') from None
    return fcl


class _CacheEntry(object):
    __slots__ = ('ref', 'content_key', 'bvh')

    def __init__(self, ref, content_key, bvh):
        self.ref = ref
        self.content_key = content_key
        self.bvh = bvh


def _content_key(mesh):
    # trimesh's TrackedArray caches its hash until the array is modified,
    # so this is cheap (sub-microsecond) for an unchanged mesh.
    return hash(mesh.vertices), hash(mesh.faces)


def _drop_entry(key, ref):
    entry = _BVH_CACHE.get(key)
    if entry is not None and entry.ref is ref:
        del _BVH_CACHE[key]


def _build_bvh(fcl, mesh):
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    model = fcl.BVHModel()
    model.beginModel(len(faces), len(vertices))
    model.addSubModel(vertices, faces)
    model.endModel()
    return model


def cached_bvh(mesh):
    """Return the cached ``fcl.BVHModel`` of a mesh.

    The BVH is built on the first call for a mesh object and reused
    afterwards.  It is rebuilt when the mesh's vertices or faces have
    changed since it was built, and dropped from the cache when the mesh
    is garbage collected.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Mesh in its own (local) frame.

    Returns
    -------
    bvh : fcl.BVHModel
        BVH of the mesh's triangles.  The same object is returned for
        repeated calls on an unchanged mesh.
    """
    fcl = _import_fcl()
    key = id(mesh)
    content_key = _content_key(mesh)
    entry = _BVH_CACHE.get(key)
    if (entry is not None and entry.ref() is mesh
            and entry.content_key == content_key):
        return entry.bvh
    bvh = _build_bvh(fcl, mesh)
    ref = weakref.ref(mesh, lambda r, k=key: _drop_entry(k, r))
    _BVH_CACHE[key] = _CacheEntry(ref, content_key, bvh)
    return bvh


def clear_bvh_cache():
    """Drop every cached BVH."""
    _BVH_CACHE.clear()


def bvh_cache_size():
    """Return the number of meshes that currently have a cached BVH."""
    return len(_BVH_CACHE)


def _pose_matrix(pose):
    """(4, 4) float matrix of a pose given as None, matrix or Coordinates."""
    if pose is None:
        return None
    if isinstance(pose, Coordinates):
        return pose.worldcoords().T()
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(
            'pose must be a (4, 4) homogeneous matrix or a Coordinates, '
            'got an array of shape {}'.format(matrix.shape))
    return matrix


def _fcl_transform(fcl, pose=None, translation=None):
    matrix = _pose_matrix(pose)
    if matrix is None:
        offset = np.zeros(3)
        rotation = np.eye(3)
    else:
        offset = matrix[:3, 3].copy()
        rotation = matrix[:3, :3]
    if translation is not None:
        offset = offset + np.asarray(translation, dtype=np.float64)
    return fcl.Transform(rotation, offset)


def _collision_object(fcl, mesh, pose=None, translation=None):
    return fcl.CollisionObject(cached_bvh(mesh),
                               _fcl_transform(fcl, pose, translation))


def _pair_collides(fcl, obj_a, obj_b):
    request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)
    return fcl.collide(obj_a, obj_b, request, fcl.CollisionResult()) > 0


def mesh_pair_distance(mesh_a, mesh_b, pose_a=None, pose_b=None):
    """Minimum distance between two posed meshes using cached BVHs.

    The pair is collision-checked first and 0.0 is returned when it
    overlaps: FCL's distance query can abort the process on some
    overlapping pairs (e.g. coincident boxes), and its result for
    penetrating meshes is not a penetration depth anyway.

    Parameters
    ----------
    mesh_a, mesh_b : trimesh.Trimesh
        Meshes in their local frames.
    pose_a, pose_b : numpy.ndarray or skrobot.coordinates.Coordinates, optional
        (4, 4) world poses of the meshes; identity when omitted.

    Returns
    -------
    distance : float
        Minimum distance, 0.0 when the meshes touch or overlap.
    """
    fcl = _import_fcl()
    obj_a = _collision_object(fcl, mesh_a, pose_a)
    obj_b = _collision_object(fcl, mesh_b, pose_b)
    if _pair_collides(fcl, obj_a, obj_b):
        return 0.0
    distance = fcl.distance(obj_a, obj_b, fcl.DistanceRequest(),
                            fcl.DistanceResult())
    return max(float(distance), 0.0)


class MeshCollisionScene(object):
    """Named static obstacles queried against a posed rigid mesh.

    Obstacles are registered in an FCL ``DynamicAABBTreeCollisionManager``.
    The moving mesh is passed to each query together with its pose, and
    its BVH comes from :func:`cached_bvh`, so querying the same mesh at
    many poses (along a path, during a sweep) builds its BVH only once.
    Obstacles share cached BVHs as well, so the same mesh can be added
    several times under different names and poses.

    Examples
    --------
    >>> import trimesh
    >>> from skrobot.collision import MeshCollisionScene
    >>> scene = MeshCollisionScene()
    >>> wall = trimesh.creation.box((0.1, 1.0, 1.0))
    >>> scene.add('wall', wall, pose=trimesh.transformations.translation_matrix([1.0, 0, 0]))
    >>> part = trimesh.creation.box((0.2, 0.2, 0.2))
    >>> scene.collides(part)
    False
    >>> round(scene.distance(part), 6)
    0.85
    >>> round(scene.max_translation(part, [1, 0, 0], 2.0, tolerance=1e-4), 3)
    0.85
    """

    def __init__(self):
        self._fcl = _import_fcl()
        self._manager = self._fcl.DynamicAABBTreeCollisionManager()
        self._manager.setup()
        # name -> (mesh, fcl.CollisionObject, fcl.BVHModel); the BVH is
        # held here so its id stays valid even if the cache rebuilds it.
        self._obstacles = {}
        # id(BVH) -> names of the obstacles sharing it
        self._names_by_geometry = {}

    def __len__(self):
        return len(self._obstacles)

    def __contains__(self, name):
        return name in self._obstacles

    @property
    def names(self):
        """list of str: Names of the registered obstacles."""
        return list(self._obstacles)

    def mesh(self, name):
        """Return the mesh registered as obstacle ``name``."""
        return self._obstacles[name][0]

    def add(self, name, mesh, pose=None):
        """Add a static obstacle.

        Parameters
        ----------
        name : str
            Unique obstacle name.
        mesh : trimesh.Trimesh
            Obstacle mesh in its local frame.  The mesh object is stored,
            so it must not be modified while it is in the scene (re-add it
            after editing it).
        pose : numpy.ndarray or skrobot.coordinates.Coordinates, optional
            (4, 4) world pose of the obstacle; identity when omitted.
        """
        if name in self._obstacles:
            raise ValueError('obstacle {!r} already exists'.format(name))
        bvh = cached_bvh(mesh)
        obj = self._fcl.CollisionObject(bvh, _fcl_transform(self._fcl, pose))
        self._obstacles[name] = (mesh, obj, bvh)
        self._names_by_geometry.setdefault(id(bvh), []).append(name)
        self._manager.registerObject(obj)
        self._manager.setup()

    def remove(self, name):
        """Remove the obstacle ``name``.

        Raises
        ------
        KeyError
            If there is no obstacle with that name.
        """
        _, obj, bvh = self._obstacles.pop(name)
        self._manager.unregisterObject(obj)
        self._manager.setup()
        names = self._names_by_geometry[id(bvh)]
        names.remove(name)
        if not names:
            del self._names_by_geometry[id(bvh)]

    def set_pose(self, name, pose):
        """Move the obstacle ``name`` to a new world pose.

        Parameters
        ----------
        name : str
            Obstacle name.
        pose : numpy.ndarray or skrobot.coordinates.Coordinates
            (4, 4) world pose.
        """
        obj = self._obstacles[name][1]
        obj.setTransform(_fcl_transform(self._fcl, pose))
        self._manager.update(obj)

    def collides(self, mesh, pose=None, translation=None,
                 return_names=False):
        """Check whether a posed mesh hits any obstacle.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            Query mesh in its local frame.
        pose : numpy.ndarray or skrobot.coordinates.Coordinates, optional
            (4, 4) world pose of the mesh; identity when omitted.
        translation : array_like, optional
            (3,) world-frame offset added to the pose's translation.
        return_names : bool
            If True, also return the names of every obstacle in contact.

        Returns
        -------
        hit : bool
            True if the mesh touches or overlaps an obstacle.
        names : set of str
            Colliding obstacle names; only when ``return_names`` is True.
        """
        fcl = self._fcl
        if len(self._obstacles) == 0:
            return (False, set()) if return_names else False
        query = _collision_object(fcl, mesh, pose, translation)
        request = fcl.CollisionRequest(num_max_contacts=1,
                                       enable_contact=False)
        if not return_names:
            cdata = fcl.CollisionData(request)
            self._manager.collide(query, cdata, fcl.defaultCollisionCallback)
            return bool(cdata.result.is_collision)

        # One contact per broadphase pair is enough to name the obstacle,
        # and the search must not stop at the first colliding pair.
        geometries = []

        def callback(o1, o2, _data):
            result = fcl.CollisionResult()
            if fcl.collide(o1, o2, request, result) > 0:
                contact = result.contacts[0]
                geometries.append(contact.o1)
                geometries.append(contact.o2)
            return False

        self._manager.collide(query, None, callback)
        names = set()
        query_geom_id = id(cached_bvh(mesh))
        for geom_id in set(id(geom) for geom in geometries):
            candidates = self._names_by_geometry.get(geom_id, [])
            if len(candidates) == 1 and geom_id != query_geom_id:
                names.add(candidates[0])
                continue
            # The BVH is shared by several obstacles (or by the query
            # mesh itself), so the contact alone does not say which one.
            for name in candidates:
                if _pair_collides(fcl, query, self._obstacles[name][1]):
                    names.add(name)
        return len(names) > 0, names

    def distance(self, mesh, pose=None, translation=None):
        """Minimum distance from a posed mesh to the obstacles.

        The query is collision-checked first and 0.0 is returned on
        contact, for the reason given in :func:`mesh_pair_distance`.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            Query mesh in its local frame.
        pose : numpy.ndarray or skrobot.coordinates.Coordinates, optional
            (4, 4) world pose of the mesh; identity when omitted.
        translation : array_like, optional
            (3,) world-frame offset added to the pose's translation.

        Returns
        -------
        distance : float
            Minimum distance; ``inf`` for an empty scene and 0.0 when the
            mesh touches or overlaps an obstacle.
        """
        fcl = self._fcl
        if len(self._obstacles) == 0:
            return np.inf
        query = _collision_object(fcl, mesh, pose, translation)
        cdata = fcl.CollisionData(
            fcl.CollisionRequest(num_max_contacts=1, enable_contact=False))
        self._manager.collide(query, cdata, fcl.defaultCollisionCallback)
        if cdata.result.is_collision:
            return 0.0
        ddata = fcl.DistanceData()
        self._manager.distance(query, ddata, fcl.defaultDistanceCallback)
        return max(float(ddata.result.min_distance), 0.0)

    def max_translation(self, mesh, direction, max_distance, pose=None,
                        tolerance=1e-4):
        """How far a posed mesh can translate along a direction.

        Conservative advancement: at clearance ``d`` the mesh can move by
        any distance below ``d`` in any direction without contact (the
        obstacle distance changes by at most the travelled length), so it
        advances by ``d - tolerance / 2`` and re-measures.  Every pose in
        ``[0, returned travel]`` is therefore collision-free, the pose at
        the returned travel keeps a clearance of at least
        ``tolerance / 2``, and thin obstacles cannot be tunnelled through.
        The sweep stops once the clearance is ``tolerance`` or less.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            Moving mesh in its local frame.
        direction : array_like
            (3,) world-frame direction of motion; normalized internally.
        max_distance : float
            Travel after which the sweep stops as unobstructed.
        pose : numpy.ndarray or skrobot.coordinates.Coordinates, optional
            (4, 4) world pose of the mesh at the start of the sweep.
        tolerance : float
            Clearance at or below which the mesh counts as blocked.  It
            also bounds the work: every step advances at least
            ``tolerance / 2``.  Moving through a passage narrower than
            ``tolerance`` is reported as blocked.

        Returns
        -------
        travel : float
            Collision-free travel along ``direction``.  Equal to
            ``max_distance`` when nothing is hit, and 0.0 when the mesh
            already starts within ``tolerance`` of an obstacle.

        Notes
        -----
        The clearance is the distance to the nearest obstacle in any
        direction, so a mesh sliding parallel to a wall closer than
        ``tolerance`` is blocked although nothing lies ahead of it.
        """
        if tolerance <= 0.0:
            raise ValueError('tolerance must be positive')
        direction = np.asarray(direction, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm == 0.0:
            raise ValueError('direction must be non-zero')
        direction = direction / norm
        max_distance = float(max_distance)
        travelled = 0.0
        while travelled < max_distance:
            clearance = self.distance(mesh, pose, direction * travelled)
            if clearance <= tolerance:
                return travelled
            travelled = min(travelled + clearance - 0.5 * tolerance,
                            max_distance)
        return max_distance

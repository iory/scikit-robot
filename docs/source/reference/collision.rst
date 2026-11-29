Collision
=========

Mesh collision scene
--------------------

:class:`~skrobot.collision.MeshCollisionScene` checks a posed rigid mesh
(a held object, a gripper, a tool) against named static obstacles with
python-fcl (``pip install python-fcl``).  The FCL BVH of every mesh is built
once and cached, so querying the same mesh at many poses only updates its
transform -- unlike ``trimesh.collision.CollisionManager``, whose
``in_collision_single`` / ``min_distance_single`` rebuild the query mesh's
BVH on every call.  Poses are (4, 4) matrices or
:class:`~skrobot.coordinates.Coordinates`.

.. code-block:: python

   import trimesh
   from skrobot.collision import MeshCollisionScene
   from skrobot.coordinates import Coordinates

   scene = MeshCollisionScene()
   scene.add('table', trimesh.creation.box((1.0, 1.0, 0.05)),
             Coordinates(pos=[0.0, 0.0, -0.2]))
   part = trimesh.load('part.stl')

   for coords in path:            # one BVH build for the whole path
       if scene.collides(part, coords):
           break
   clearance = scene.distance(part, coords)
   # How far can the part move down before touching the table?
   travel = scene.max_translation(part, [0, 0, -1], 0.5, pose=coords)

:meth:`~skrobot.collision.MeshCollisionScene.max_translation` uses
conservative advancement on the exact obstacle distance, so every pose up to
the returned travel is collision-free and thin obstacles cannot be skipped.
Meshes are treated as surfaces: a part entirely inside an obstacle without
touching its triangles is not reported as colliding.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   skrobot.collision.MeshCollisionScene
   skrobot.collision.mesh_pair_distance
   skrobot.collision.cached_bvh
   skrobot.collision.clear_bvh_cache

import unittest

import numpy as np
import trimesh

from skrobot.collision import cached_bvh
from skrobot.collision import is_fcl_available
from skrobot.collision import mesh_pair_distance
from skrobot.collision import MeshCollisionScene
from skrobot.coordinates import Coordinates


def _translation(xyz):
    return trimesh.transformations.translation_matrix(xyz)


def _l_shape():
    # Non-convex, so trimesh's CollisionManager uses a BVH for it too.
    return trimesh.util.concatenate([
        trimesh.creation.box((0.2, 0.05, 0.05)),
        trimesh.creation.box((0.05, 0.2, 0.05)).apply_translation(
            [0.075, 0.075, 0.0])])


def _poses():
    rotated = trimesh.transformations.rotation_matrix(
        np.pi / 5, [0.3, 1.0, 0.2])
    rotated[:3, 3] = [0.3, 0.1, 0.05]
    tilted = trimesh.transformations.rotation_matrix(
        np.pi / 7, [1.0, 0.2, 0.0])
    tilted[:3, 3] = [0.1, 0.62, 0.3]
    return [
        _translation([0.2, 0.0, 0.0]),   # crosses the box's +x face
        _translation([0.4, 0.0, 0.0]),   # clear of the box
        _translation([0.0, 0.85, 0.0]),  # crosses the sphere's surface
        _translation([0.0, 0.5, 0.4]),   # between both
        rotated,
        tilted,
    ]


@unittest.skipUnless(is_fcl_available(), 'python-fcl is not installed')
class TestMeshCollisionScene(unittest.TestCase):

    def setUp(self):
        from trimesh.collision import CollisionManager

        self.box = trimesh.creation.box((0.4, 0.4, 0.4))
        self.sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.3)
        self.part = trimesh.creation.box((0.2, 0.3, 0.1))
        self.l_part = _l_shape()
        self.scene = MeshCollisionScene()
        self.reference = CollisionManager()
        for name, mesh, pose in (
                ('box', self.box, np.eye(4)),
                ('sphere', self.sphere, _translation([0.0, 1.2, 0.0]))):
            self.scene.add(name, mesh, pose)
            self.reference.add_object(name, mesh, transform=pose)

    def test_agrees_with_trimesh_collision_manager(self):
        hits = 0
        for pose in _poses():
            expected_hit, expected_names = self.reference.in_collision_single(
                self.l_part, transform=pose, return_names=True)
            hit, names = self.scene.collides(self.l_part, pose,
                                             return_names=True)
            self.assertEqual(hit, expected_hit)
            self.assertEqual(names, expected_names)
            self.assertEqual(self.scene.collides(self.l_part, pose), hit)
            expected = max(
                self.reference.min_distance_single(self.l_part, pose), 0.0)
            self.assertAlmostEqual(self.scene.distance(self.l_part, pose),
                                   expected, places=6)
            hits += int(hit)
        # Both outcomes are covered.
        self.assertGreater(hits, 0)
        self.assertLess(hits, len(_poses()))

    def test_coordinates_pose_and_translation(self):
        pose = _translation([0.0, 0.5, 0.4])
        coords = Coordinates(pos=[0.0, 0.5, 0.4])
        self.assertAlmostEqual(self.scene.distance(self.part, coords),
                               self.scene.distance(self.part, pose))
        self.assertAlmostEqual(
            self.scene.distance(self.part, translation=[0.0, 0.5, 0.4]),
            self.scene.distance(self.part, pose))

    def test_bvh_is_cached_and_rebuilt_on_edit(self):
        import fcl

        part = self.part
        first = cached_bvh(part)
        self.assertIsInstance(first, fcl.BVHModel)
        self.scene.collides(part, _translation([2.0, 0.0, 0.0]))
        self.scene.distance(part, _translation([2.0, 0.0, 0.0]))
        self.scene.max_translation(part, [1.0, 0.0, 0.0], 0.5,
                                   pose=_translation([2.0, 0.0, 0.0]))
        self.assertIs(cached_bvh(part), first)
        part.vertices *= 2.0
        second = cached_bvh(part)
        self.assertIsNot(second, first)
        self.assertIs(cached_bvh(part), second)

    def test_add_remove_and_set_pose(self):
        pose = _translation([0.0, 0.85, 0.0])
        self.assertTrue(self.scene.collides(self.part, pose))
        self.scene.set_pose('sphere', _translation([5.0, 0.0, 0.0]))
        self.assertFalse(self.scene.collides(self.part, pose))
        self.scene.remove('sphere')
        self.assertEqual(self.scene.names, ['box'])
        crossing = _translation([0.2, 0.0, 0.0])
        self.assertTrue(self.scene.collides(self.part, crossing))
        self.scene.remove('box')
        self.assertFalse(self.scene.collides(self.part, crossing))
        self.assertEqual(self.scene.distance(self.part), np.inf)

    def test_shared_mesh_names(self):
        # The same mesh twice: the contact alone cannot tell them apart.
        self.scene.add('box2', self.box, _translation([0.0, -1.0, 0.0]))
        hit, names = self.scene.collides(
            self.part, _translation([0.0, -0.75, 0.0]), return_names=True)
        self.assertTrue(hit)
        self.assertEqual(names, {'box2'})

    def test_max_translation_stops_before_contact(self):
        tolerance = 1e-4
        # The part's +x face starts 0.4 m from the box's -x face.
        start = _translation([-0.7, 0.0, 0.0])
        travel = self.scene.max_translation(self.part, [1.0, 0.0, 0.0], 2.0,
                                            pose=start, tolerance=tolerance)
        self.assertLessEqual(travel, 0.4)
        self.assertGreater(travel, 0.4 - tolerance)
        offset = np.array([travel, 0.0, 0.0])
        self.assertFalse(self.scene.collides(self.part, start, offset))
        self.assertTrue(self.scene.collides(
            self.part, start, offset + [2 * tolerance, 0.0, 0.0]))
        # Unobstructed direction and starting in contact.
        self.assertEqual(self.scene.max_translation(
            self.part, [-1.0, 0.0, 0.0], 2.0, pose=start), 2.0)
        self.assertEqual(self.scene.max_translation(
            self.part, [1.0, 0.0, 0.0], 2.0,
            pose=_translation([-0.2, 0.0, 0.0])), 0.0)

    def test_max_translation_does_not_tunnel(self):
        wall = trimesh.creation.box((0.001, 1.0, 1.0))
        scene = MeshCollisionScene()
        scene.add('wall', wall, _translation([0.5, 0.0, 0.0]))
        travel = scene.max_translation(self.part, [1.0, 0.0, 0.0], 1.0,
                                       tolerance=1e-3)
        self.assertLess(travel, 0.5 - 0.0005 - 0.1 + 1e-9)
        self.assertFalse(scene.collides(self.part,
                                        translation=[travel, 0.0, 0.0]))


@unittest.skipUnless(is_fcl_available(), 'python-fcl is not installed')
class TestMeshPairDistance(unittest.TestCase):

    def test_overlapping_pair_returns_zero(self):
        box = trimesh.creation.box((0.2, 0.2, 0.2))
        # Coincident and partially overlapping copies.
        self.assertEqual(mesh_pair_distance(box, box.copy()), 0.0)
        self.assertEqual(
            mesh_pair_distance(box, box, None, _translation([0.1, 0, 0])),
            0.0)

    def test_separated_pair(self):
        box = trimesh.creation.box((0.2, 0.2, 0.2))
        distance = mesh_pair_distance(box, box, None,
                                      Coordinates(pos=[0.5, 0.0, 0.0]))
        self.assertAlmostEqual(distance, 0.3, places=6)

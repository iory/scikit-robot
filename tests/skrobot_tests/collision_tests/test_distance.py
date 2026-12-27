import unittest

import numpy as np

from skrobot.collision import Box
from skrobot.collision import Capsule
from skrobot.collision import capsule_box_distance
from skrobot.collision import Sphere
from skrobot.collision import sphere_box_distance


class TestBoxDistance(unittest.TestCase):

    def setUp(self):
        self.box = Box(center=np.zeros(3), half_extents=np.ones(3),
                       rotation=None)

    def _capsule_distance(self, p1, p2):
        capsule = Capsule(p1=np.array(p1, dtype=float),
                          p2=np.array(p2, dtype=float), radius=0.1)
        return float(capsule_box_distance(capsule, self.box))

    def test_sphere_center_inside_box(self):
        for center, expected in [([0.0, 0.0, 0.0], -1.1),
                                 ([0.7, 0.0, 0.0], -0.4),
                                 ([0.2, -0.9, 0.5], -0.2)]:
            sphere = Sphere(center=np.array(center), radius=0.1)
            self.assertAlmostEqual(
                float(sphere_box_distance(sphere, self.box)), expected,
                places=4)

    def test_capsule_crossing_corner(self):
        # The axis passes through the box near one of its edges, far from
        # the point of the axis which is closest to the box center.
        self.assertAlmostEqual(
            self._capsule_distance([2.0, 0.0, 0.0], [0.0, 1.8, 0.0]),
            -1.0 / 19.0 - 0.1, places=4)

    def test_capsule_near_edge(self):
        self.assertAlmostEqual(
            self._capsule_distance([3.0, 0.0, 0.0], [0.0, 3.0, 0.0]),
            np.sqrt(2) * 0.5 - 0.1, places=4)

    def test_capsule_deepest_point(self):
        # The segment goes through the whole box.
        self.assertAlmostEqual(
            self._capsule_distance([-3.0, 0.5, 0.0], [3.0, 0.5, 0.0]),
            -0.5 - 0.1, places=4)

    def test_capsule_matches_sampling(self):
        rng = np.random.default_rng(0)
        t = np.linspace(0.0, 1.0, 20001)[:, None]
        for _ in range(100):
            p1, p2 = rng.uniform(-2.0, 2.0, (2, 3))
            q = np.abs(p1 + t * (p2 - p1)) - 1.0
            sdf = np.where(
                q.max(axis=1) > 0.0,
                np.linalg.norm(np.maximum(q, 0.0), axis=1), q.max(axis=1))
            self.assertAlmostEqual(
                self._capsule_distance(p1, p2), sdf.min() - 0.1, places=3)

    def test_capsule_batch(self):
        p1 = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        p2 = np.array([[0.0, 1.8, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
        capsule = Capsule(p1=p1, p2=p2, radius=0.1)
        distances = capsule_box_distance(capsule, self.box)
        np.testing.assert_allclose(
            distances,
            [self._capsule_distance(a, b) for a, b in zip(p1, p2)])


if __name__ == '__main__':
    unittest.main()

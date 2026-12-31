"""The inverse dynamics cached on a robot must follow changes of the robot."""

import unittest

import numpy as np

from skrobot.pycompat import HAS_JAX

from .test_branched import _central_difference
from .test_branched import _potential_energy
from .test_branched import _robot
from .test_branched import GRAVITY


class TestInverseDynamicsCache(unittest.TestCase):

    def _check_gravity(self, robot, backend='numpy'):
        grad = _central_difference(robot, lambda: _potential_energy(robot))
        for method in (robot.torque_vector, robot.inverse_dynamics):
            np.testing.assert_allclose(
                method(gravity=GRAVITY, backend=backend), grad,
                rtol=1e-3, atol=1e-4)

    def test_gravity_follows_the_base(self):
        for backend in ('numpy', 'jax') if HAS_JAX else ('numpy',):
            robot = _robot()
            self._check_gravity(robot, backend)
            robot.rotate(1.0, 'x')
            robot.translate([0.1, -0.2, 0.3])
            self._check_gravity(robot, backend)

    def test_moving_the_base_does_not_rebuild(self):
        robot = _robot()
        fn = robot._get_cached_inverse_dynamics_fn()
        robot.rotate(1.0, 'x')
        self.assertIs(robot._get_cached_inverse_dynamics_fn(), fn)

    def test_external_forces_follow_the_base(self):
        force = np.array([0.3, -1.0, 2.0])
        robot = _robot()
        robot.torque_vector()
        robot.rotate(1.0, 'x')
        fresh = _robot()
        fresh.rotate(1.0, 'x')
        for target in (True, False):
            tau, expected = [
                r.torque_vector(
                    force_list=[force], gravity=GRAVITY,
                    target_coords=[r.la2] if target else None)
                for r in (robot, fresh)]
            np.testing.assert_allclose(tau, expected, atol=1e-9)
        jtf = _central_difference(robot, lambda: robot.la2.worldpos() @ force)
        np.testing.assert_allclose(
            robot.torque_vector(force_list=[force], target_coords=[robot.la2],
                                gravity=np.zeros(3)),
            -jtf, rtol=1e-3, atol=1e-5)

    def test_centroid_and_inertia_changes_are_noticed(self):
        robot = _robot()
        self._check_gravity(robot)
        robot.la2.centroid = np.array([0.3, 0.1, -0.2])
        self._check_gravity(robot)

        def accelerate():
            av = robot.angle_vector().copy()
            step = 1e-4 * np.ones_like(av)
            return robot.torque_vector(
                calc_statics_p=False, dt=0.01,
                av_prev=av + step, av=av, av_next=av + step)

        before = accelerate()
        robot.la0.inertia_tensor = 10 * np.eye(3)
        self.assertGreater(np.abs(accelerate() - before).max(), 1.0)

    def test_links_outside_the_joint_list_are_followed(self):
        from skrobot.model import RobotModel

        from .test_branched import _branched_urdf
        # a2 is left out of the joint list, but still turns with a0.
        urdf = _branched_urdf('revolute').replace(
            '<parent link="la1"/>', '<mimic joint="a0"/><parent link="la1"/>')
        robot = RobotModel.from_urdf(urdf, include_mimic_joints=False)
        self.assertEqual(len(robot.joint_list), 5)
        for angle in (0.0, 0.8):
            robot.angle_vector(np.full(5, angle))
            self.assertAlmostEqual(robot.la2.joint.joint_angle(), angle)
            tau = robot.torque_vector(gravity=GRAVITY)
            robot._cached_inverse_dynamics_fns = {}
            np.testing.assert_allclose(
                robot.torque_vector(gravity=GRAVITY), tau, atol=1e-9)


if __name__ == '__main__':
    unittest.main()

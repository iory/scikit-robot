"""External moments are given in the world frame, like the forces."""

import unittest

import numpy as np

from .test_branched import _robot


class TestExternalMoments(unittest.TestCase):

    def _expected(self, robot, moment, carrying):
        """Return what the joints supply against a world-frame moment."""
        return np.array([
            -(j.child_link.worldrot() @ np.asarray(j.axis)) @ moment
            if j.child_link.name in carrying and j.joint_type != 'prismatic'
            else 0.0
            for j in robot.joint_list])

    def test_moment_is_in_the_world_frame(self):
        robot = _robot()
        moment = np.array([0.5, -1.0, 2.0])
        zero = np.zeros(3)
        expected = self._expected(robot, moment, ('la0', 'la1', 'la2'))
        av = robot.angle_vector().copy()
        for kwargs in ({}, dict(calc_statics_p=False, av_prev=av, av=av,
                                av_next=av)):
            np.testing.assert_allclose(
                robot.torque_vector(
                    moment_list=[moment], target_coords=[robot.la2],
                    gravity=zero, **kwargs),
                expected, atol=1e-6)
        np.testing.assert_allclose(
            robot.inverse_dynamics(
                external_moments=[moment], external_coords=[robot.la2],
                gravity=zero),
            expected, atol=1e-6)

    def test_moment_equals_a_force_couple(self):
        from skrobot.coordinates import make_cascoords
        robot = _robot()
        force = np.array([0.3, -1.0, 2.0])
        arm = np.array([0.1, 0.2, -0.3])
        points = [make_cascoords(pos=robot.la2.worldpos() + sign * arm / 2)
                  for sign in (1, -1)]
        for point in points:
            robot.la2.assoc(point)
        couple = robot.torque_vector(
            force_list=[force, -force], target_coords=points,
            gravity=np.zeros(3))
        moment = robot.torque_vector(
            moment_list=[np.cross(arm, force)], target_coords=[robot.la2],
            gravity=np.zeros(3))
        np.testing.assert_allclose(moment, couple, atol=1e-6)

    def test_moments_without_target_coords(self):
        robot = _robot()
        moment = np.array([0.5, -1.0, 2.0])
        first = robot.joint_list[0].child_link
        np.testing.assert_allclose(
            robot.torque_vector(moment_list=[moment], gravity=np.zeros(3)),
            self._expected(robot, moment, (first.name,)), atol=1e-6)

    def test_moment_after_turning_the_base(self):
        robot = _robot()
        robot.torque_vector()
        robot.rotate(1.0, 'x')
        moment = np.array([0.5, -1.0, 2.0])
        np.testing.assert_allclose(
            robot.torque_vector(
                moment_list=[moment], target_coords=[robot.la2],
                gravity=np.zeros(3)),
            self._expected(robot, moment, ('la0', 'la1', 'la2')), atol=1e-6)

    def test_built_function_takes_world_frame_moments(self):
        from skrobot.backend import get_backend
        from skrobot.dynamics import build_inverse_dynamics_fn
        robot = _robot()
        links = [j.child_link for j in robot.joint_list]
        moments = np.zeros((len(links), 3))
        moments[links.index(robot.la2)] = [0.5, -1.0, 2.0]
        fn = build_inverse_dynamics_fn(
            robot, links, backend=get_backend('numpy'))
        q = robot.angle_vector()
        zero = np.zeros(len(links))
        for motion in ({}, dict(qd=zero, qdd=zero)):
            np.testing.assert_allclose(
                fn(q, gravity=np.zeros(3), external_moments=moments, **motion),
                self._expected(robot, np.array([0.5, -1.0, 2.0]),
                               ('la0', 'la1', 'la2')), atol=1e-6)


if __name__ == '__main__':
    unittest.main()

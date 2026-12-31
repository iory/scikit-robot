"""torque_vector on a moving base, checked with equivalent joints.

A base that moves like a joint must load the other joints exactly as when
that joint moves instead.
"""

import unittest

import numpy as np

from skrobot.coordinates import Coordinates
from skrobot.pycompat import HAS_JAX

from .test_branched import _central_difference
from .test_branched import _potential_energy
from .test_branched import _robot
from .test_branched import GRAVITY


# Shorter steps drown the second difference in the float32 rounding of the FK.
DT = 1e-2


def _with_base_joints(joints):
    """Put the branched robot on extra joints below its base."""
    from skrobot.models.urdf import RobotModelFromURDF

    from .test_branched import _branched_urdf
    from .test_branched import _joint
    parts = ['<link name="ground"/>']
    parent = 'ground'
    for i, (jtype, axis) in enumerate(joints):
        child = 'base' if i == len(joints) - 1 else 'mount{}'.format(i)
        if child != 'base':
            parts.append('<link name="{}"/>'.format(child))
        parts.append(_joint('m{}'.format(i), jtype, parent, child,
                            '0.1 0.2 0.3', axis))
        parent = child
    robot = RobotModelFromURDF(urdf=_branched_urdf().replace(
        '</robot>', ''.join(parts) + '</robot>'))
    return robot


class TestMovingBase(unittest.TestCase):

    def test_moving_base_equals_moving_joints(self):
        joints = [('prismatic', '1 0 0'), ('revolute', '0 1 0'),
                  ('revolute', '1 0 1')]
        full = _with_base_joints(joints)
        names = [j.name for j in full.joint_list]
        mount = [names.index('m{}'.format(i)) for i in range(3)]
        rest = [names.index(j.name) for j in _robot().joint_list]
        q = np.zeros(len(names))
        qd = np.zeros(len(names))
        qdd = np.zeros(len(names))
        q[mount], qd[mount], qdd[mount] = (
            [0.2, 0.4, -0.3], [0.5, 1.0, -0.8], [2.0, -3.0, 4.0])
        q[rest] = [0.3, -0.5, 0.1, 0.4, -0.7, 0.6]
        for joint_speed in (0.0, 1.0):
            qd[rest] = joint_speed * np.array([1, -0.5, 0.2, 0.7, -1, 0.3])
            qdd[rest] = joint_speed * np.array([2, 1, -1, 0.5, 1.5, -2])
            avs, roots = [], []
            for step in (-1, 0, 1):
                t = step * DT
                avs.append(q + qd * t + qdd * t ** 2 / 2)
                full.angle_vector(avs[-1])
                roots.append(full.base.copy_worldcoords())
            expected = full.torque_vector(
                calc_statics_p=False, dt=DT, av_prev=avs[0], av=avs[1],
                av_next=avs[2], gravity=GRAVITY)[rest]
            for backend in ('numpy', 'jax') if HAS_JAX else ('numpy',):
                robot = _robot()
                tau = robot.torque_vector(
                    calc_statics_p=False, dt=DT, av_prev=avs[0][rest],
                    av=avs[1][rest], av_next=avs[2][rest],
                    root_coords_prev=roots[0], root_coords=roots[1],
                    root_coords_next=roots[2], gravity=GRAVITY,
                    backend=backend)
                np.testing.assert_allclose(
                    tau, expected, rtol=1e-2, atol=2e-2, err_msg=backend)

    def test_free_fall_takes_no_torque(self):
        robot = _robot()
        roots = [Coordinates(pos=GRAVITY * t ** 2 / 2)
                 for t in (-0.1, 0.0, 0.1)]
        tau = robot.torque_vector(
            calc_statics_p=False, dt=0.1, root_coords_prev=roots[0],
            root_coords=roots[1], root_coords_next=roots[2], gravity=GRAVITY)
        np.testing.assert_allclose(tau, 0, atol=1e-6)

    def test_root_coords_turn_the_robot_without_moving_it(self):
        robot = _robot()
        turned = _robot()
        turned.rotate(1.0, 'x')
        grad = _central_difference(turned, lambda: _potential_energy(turned))
        before = robot.root_link.worldrot().copy()
        tau = robot.torque_vector(
            root_coords=turned.root_link.copy_worldcoords(), gravity=GRAVITY)
        np.testing.assert_allclose(tau, grad, rtol=1e-3, atol=1e-4)
        np.testing.assert_array_equal(robot.root_link.worldrot(), before)


if __name__ == '__main__':
    unittest.main()

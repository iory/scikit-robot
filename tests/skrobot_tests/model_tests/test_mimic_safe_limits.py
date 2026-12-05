import logging
import unittest

import numpy as np

from skrobot.model import joint as joint_module
from skrobot.model import LinearJoint
from skrobot.model import Link
from skrobot.model import RotationalJoint


def _joint(name, lo, hi, cls=RotationalJoint, **kwargs):
    return cls(child_link=Link(name=name), name=name,
               min_angle=lo, max_angle=hi, **kwargs)


class TestMimicSafeLimits(unittest.TestCase):

    def test_without_followers_it_is_the_joints_own_range(self):
        self.assertEqual(_joint('a', -1.0, 2.0).mimic_safe_limits(),
                         (-1.0, 2.0))

    def test_a_follower_narrows_the_range(self):
        driver = _joint('driver', -1.0, 1.0)
        follower = _joint('follower', -0.5, 0.5)
        driver.register_mimic_joint(follower, 2.0, 0.1)
        lower, upper = driver.mimic_safe_limits()
        self.assertAlmostEqual(lower, -0.3)
        self.assertAlmostEqual(upper, 0.2)
        # over that range the coupling is exact: the follower is not clamped
        for q in np.linspace(lower, upper, 7):
            driver.joint_angle(q)
            self.assertAlmostEqual(follower.joint_angle(), 2.0 * q + 0.1)

    def test_a_negative_multiplier_swaps_the_bounds(self):
        driver = _joint('driver', -1.0, 1.0)
        driver.register_mimic_joint(_joint('f', 0.0, 0.4), -1.0, 0.0)
        self.assertEqual(driver.mimic_safe_limits(), (-0.4, 0.0))

    def test_followers_of_followers_count(self):
        a, b, c = _joint('a', -1.0, 1.0), _joint('b', -1.0, 1.0), \
            _joint('c', -0.1, 0.1)
        a.register_mimic_joint(b, 1.0, 0.0)
        b.register_mimic_joint(c, 1.0, 0.0)
        self.assertEqual(a.mimic_safe_limits(), (-0.1, 0.1))

    def test_no_common_range_is_refused(self):
        driver = _joint('driver', -1.0, 1.0)
        driver.register_mimic_joint(_joint('f', -0.1, 0.1), 1.0, 5.0)
        with self.assertRaises(ValueError):
            driver.mimic_safe_limits()

    def test_a_loop_is_refused(self):
        a, b = _joint('a', -1.0, 1.0), _joint('b', -1.0, 1.0)
        a.register_mimic_joint(b, 1.0, 0.0)
        b.register_mimic_joint(a, 1.0, 0.0)
        with self.assertRaises(ValueError):
            a.mimic_safe_limits()


class TestZeroVelocityWarning(unittest.TestCase):

    def test_only_the_first_joint_is_a_warning(self):
        joint_module._warned_zero_velocity = False
        with self.assertLogs('skrobot.model.joint', logging.DEBUG) as logs:
            _joint('r1', -1.0, 1.0, max_joint_velocity=0.0)
            _joint('r2', -1.0, 1.0, max_joint_velocity=0.0)
            _joint('l1', -1.0, 1.0, cls=LinearJoint, max_joint_velocity=0.0)
        levels = [r.levelname for r in logs.records]
        self.assertEqual(levels, ['WARNING', 'DEBUG', 'DEBUG'])

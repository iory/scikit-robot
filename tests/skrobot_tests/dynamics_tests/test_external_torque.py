"""estimate_external_torque on a spring-held joint pushed by hand."""

import unittest

import numpy as np


class TestEstimateExternalTorque(unittest.TestCase):

    def test_recovers_the_torque_that_deflected_the_joints(self):
        from skrobot.backend import get_backend
        from skrobot.dynamics import estimate_external_torque
        stiffness = np.array([10.0, 20.0])
        tau_gravity = np.array([-5.0, 1.0])
        q_cmd = np.array([0.1, -0.2])
        for pushed in ([0.0, 0.0], [1.0, 0.0], [-2.0, 3.0]):
            pushed = np.array(pushed)
            # At rest: stiffness * (q_cmd - q) + pushed = tau_gravity
            q_actual = q_cmd + (pushed - tau_gravity) / stiffness
            tau = estimate_external_torque(
                q_cmd, q_actual, stiffness, masses=None, coms=None,
                gravity_fn=lambda q, masses, coms, gravity: tau_gravity,
                backend=get_backend('numpy'))
            np.testing.assert_allclose(tau, pushed, atol=1e-12)


if __name__ == '__main__':
    unittest.main()

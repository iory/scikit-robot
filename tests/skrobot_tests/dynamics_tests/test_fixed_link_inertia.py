"""A mass must weigh and resist the same on a moving link or fixed to it."""

import unittest

import numpy as np

from skrobot.pycompat import HAS_JAX


INERTIAL = """<inertial>
      <origin xyz="{com}"/><mass value="{mass}"/>
      <inertia ixx="0.01" iyy="0.03" izz="0.05" ixy="0" ixz="0" iyz="0"/>
    </inertial>"""

# (joint type, parent, axis, mass)
SPEC = [
    ('revolute', 'base', '0 0 1', 1.0),
    ('revolute', 'l0', '0 1 0', 0.8),
    ('prismatic', 'l1', '1 0 0', 0.5),
    ('revolute', 'l2', '1 0 1', 0.7),
    ('revolute', 'l0', '0 1 0', 0.9),
]


def _robot(on_fixed_link):
    """Build the robot with its masses on the moving or on fixed links."""
    from skrobot.coordinates.math import rpy_matrix
    from skrobot.models.urdf import RobotModelFromURDF
    com, rpy = '0.1 0.02 -0.03', '0.3 -0.2 0.5'
    parts = ['<robot name="r">', '<link name="base"/>']
    for i, (jtype, parent, axis, mass) in enumerate(SPEC):
        body = INERTIAL.format(com=com, mass=mass)
        tool = INERTIAL.format(com='0 0 0', mass=mass)
        parts.append('<link name="l{}">{}</link>'.format(
            i, '' if on_fixed_link else body))
        parts.append("""<joint name="j{i}" type="{t}">
    <parent link="{p}"/><child link="l{i}"/>
    <origin xyz="0.2 0.1 0.1" rpy="0.1 0.2 0.3"/><axis xyz="{a}"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/>
  </joint>""".format(i=i, t=jtype, p=parent, a=axis))
        if on_fixed_link:
            parts.append('<link name="t{}">{}</link>'.format(i, tool))
            parts.append("""<joint name="f{i}" type="fixed">
    <parent link="l{i}"/><child link="t{i}"/>
    <origin xyz="{c}" rpy="{r}"/>
  </joint>""".format(i=i, c=com, r=rpy))
    parts.append('</robot>')
    robot = RobotModelFromURDF(urdf='\n'.join(parts))
    roll, pitch, yaw = [float(angle) for angle in rpy.split()]
    rot = rpy_matrix(yaw, pitch, roll)
    for joint in robot.joint_list:
        link = joint.child_link
        if on_fixed_link:
            # A link without <inertial> is loaded with a small default mass.
            link.mass = 0.0
            link.inertia_tensor = np.zeros((3, 3))
        else:
            # The fixed links are turned by rpy, and their inertia with them.
            link.inertia_tensor = rot @ link.inertia_tensor @ rot.T
    return robot


class TestFixedLinkInertia(unittest.TestCase):

    def test_same_torques_wherever_the_mass_is_attached(self):
        from skrobot.backend import get_backend
        from skrobot.dynamics import build_inverse_dynamics_fn
        q = np.array([0.3, -0.5, 0.1, 0.4, -0.7])
        qd = np.array([1.0, -0.5, 0.7, 2.0, -1.5])
        qdd = np.array([-2.0, 1.0, 3.0, 0.5, 1.5])
        zero = np.zeros(5)
        for name in ('numpy', 'jax') if HAS_JAX else ('numpy',):
            moving, fixed = [
                build_inverse_dynamics_fn(
                    robot, [j.child_link for j in robot.joint_list],
                    backend=get_backend(name))
                for robot in (_robot(False), _robot(True))]
            for vel, acc in ((zero, zero), (zero, qdd), (qd, zero), (qd, qdd)):
                expected = np.asarray(moving(q, qd=vel, qdd=acc))
                self.assertGreater(np.abs(expected).max(), 0.1)
                np.testing.assert_allclose(
                    np.asarray(fixed(q, qd=vel, qdd=acc)), expected,
                    rtol=1e-4, atol=1e-5, err_msg=name)


if __name__ == '__main__':
    unittest.main()

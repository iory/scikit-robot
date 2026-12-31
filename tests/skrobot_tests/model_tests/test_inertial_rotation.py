"""The inertia of a URDF link is given in the frame of <inertial>."""

import unittest

import numpy as np


URDF = """<robot name="r">
  <link name="base">
    <inertial>
      <origin xyz="0.1 0 0" rpy="{rpy}"/><mass value="2"/>
      <inertia ixx="1" iyy="2" izz="3" ixy="0.1" ixz="0.2" iyz="0.3"/>
    </inertial>
  </link>
</robot>"""


class TestInertialRotation(unittest.TestCase):

    def _inertia(self, rpy):
        from skrobot.models.urdf import RobotModelFromURDF
        robot = RobotModelFromURDF(urdf=URDF.format(rpy=rpy))
        return robot.link_list[0].inertia_tensor

    def test_unrotated_inertia_is_kept(self):
        np.testing.assert_allclose(
            self._inertia('0 0 0'),
            [[1, 0.1, 0.2], [0.1, 2, 0.3], [0.2, 0.3, 3]])

    def test_inertia_is_turned_into_the_link_frame(self):
        # A quarter turn about z: x of the inertial frame is y of the link,
        # and its y is -x of the link.
        np.testing.assert_allclose(
            self._inertia('0 0 1.5707963267948966'),
            [[2, -0.1, -0.3], [-0.1, 1, 0.2], [-0.3, 0.2, 3]], atol=1e-12)

    def test_a_link_without_inertial_has_no_mass(self):
        from skrobot.models.urdf import RobotModelFromURDF
        robot = RobotModelFromURDF(
            urdf='<robot name="r"><link name="base"/></robot>')
        link = robot.link_list[0]
        self.assertEqual(link.mass, 0.0)
        np.testing.assert_array_equal(link.inertia_tensor, np.zeros((3, 3)))


if __name__ == '__main__':
    unittest.main()

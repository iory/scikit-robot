import os
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from numpy import testing

from skrobot.urdf import scale_urdf


URDF = """<robot name="r">
  <link name="a"/><link name="b"/><link name="c"/><link name="d"/>
  <joint name="slide" type="prismatic">
    <parent link="a"/><child link="b"/>
    <limit lower="-0.1" upper="0.4" effort="1" velocity="1"/>
    <safety_controller soft_lower_limit="-0.05" soft_upper_limit="0.3"
                       k_velocity="1"/>
  </joint>
  <joint name="slide_follower" type="prismatic">
    <parent link="b"/><child link="c"/>
    <limit lower="-0.2" upper="0.8" effort="1" velocity="1"/>
    <mimic joint="slide" multiplier="2" offset="0.1"/>
  </joint>
  <joint name="turn_follower" type="revolute">
    <parent link="c"/><child link="d"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="slide" multiplier="3" offset="0.5"/>
  </joint>
</robot>
"""


class TestScaleURDF(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_prismatic_joint_values_are_scaled(self):
        input_path = os.path.join(self.tmpdir, 'input.urdf')
        output_path = os.path.join(self.tmpdir, 'output.urdf')
        with open(input_path, 'w') as f:
            f.write(URDF)

        scale_urdf(input_path, output_path, scale=2.0)

        joints = {joint.get('name'): joint
                  for joint in ET.parse(output_path).findall('joint')}

        def values(name, tag, *attributes):
            element = joints[name].find(tag)
            return [float(element.get(a)) for a in attributes]

        testing.assert_almost_equal(
            values('slide', 'limit', 'lower', 'upper'), [-0.2, 0.8])
        testing.assert_almost_equal(
            values('slide', 'safety_controller',
                   'soft_lower_limit', 'soft_upper_limit'), [-0.1, 0.6])
        testing.assert_almost_equal(
            values('slide_follower', 'mimic', 'multiplier', 'offset'),
            [2.0, 0.2])
        # the angle stays the same for a travel twice as long
        testing.assert_almost_equal(
            values('turn_follower', 'mimic', 'multiplier', 'offset'),
            [1.5, 0.5])
        testing.assert_almost_equal(
            values('turn_follower', 'limit', 'lower', 'upper'), [-1, 1])


if __name__ == '__main__':
    unittest.main()

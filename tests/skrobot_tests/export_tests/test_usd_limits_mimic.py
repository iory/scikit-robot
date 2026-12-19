import os
import shutil
import tempfile
import unittest
import warnings

import numpy as np


try:
    from pxr import UsdPhysics
    _HAS_PXR = True
except ImportError:
    _HAS_PXR = False

from skrobot.export.usd import urdf_to_usd


_LINK = """
  <link name="{}">
    <inertial>
      <origin xyz="0 0 0.05"/>
      <mass value="0.1"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>
    </inertial>
  </link>"""
_JOINT = """
  <joint name="{name}" type="{kind}">
    <parent link="base"/>
    <child link="{name}_link"/>
    <origin xyz="{x} 0 0"/>
    <axis xyz="{axis}"/>
    <limit lower="-1.5" upper="1.5" effort="{effort}" velocity="{velocity}"/>
    {mimic}
  </joint>"""


def _robot(joints):
    """URDF text of independent joints on one base. ``joints`` is a list of
    ``(name, type, mimic or None, options)``; mimic is (joint, multiplier, offset)."""
    text = _LINK.format('base')
    for i, (name, kind, mimic, options) in enumerate(joints):
        tag = ''
        if mimic is not None:
            tag = '<mimic joint="{}" multiplier="{}" offset="{}"/>'.format(*mimic)
        values = {'effort': 10, 'velocity': 2, 'axis': '0 1 0'}
        values.update(options)
        text += _LINK.format(name + '_link')
        text += _JOINT.format(name=name, kind=kind, mimic=tag, x=0.2 * i, **values)
    return '<robot name="r">{}\n</robot>\n'.format(text)


def _api_schemas(stage, joint):
    """Every applied schema, including the PhysX ones usd-core does not know and
    so leaves out of GetAppliedSchemas()."""
    prim = stage.GetPrimAtPath('/robot/joints/' + joint)
    return prim.GetMetadata('apiSchemas').GetAddedOrExplicitItems()


@unittest.skipUnless(_HAS_PXR, 'usd-core (pxr) not installed')
class TestUsdLimitsAndMimic(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _convert(self, joints, **kwargs):
        urdf = os.path.join(self.tmpdir, 'robot.urdf')
        with open(urdf, 'w') as f:
            f.write(_robot(joints))
        out = os.path.join(self.tmpdir, 'robot{}.usda'.format(
            len(os.listdir(self.tmpdir))))
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter('always')
            stage = urdf_to_usd(urdf, out, **kwargs)
        # the links have no mesh on purpose
        self.messages = [str(w.message) for w in records
                         if 'joint' in str(w.message)]
        return stage

    def _value(self, stage, joint, attribute):
        prim = stage.GetPrimAtPath('/robot/joints/' + joint)
        self.assertTrue(prim.IsValid())
        return prim.GetAttribute(attribute).Get()

    def test_limits_cap_the_drive_and_the_speed(self):
        joints = [('turn', 'revolute', None, {}), ('slide', 'prismatic', None, {})]
        stage = self._convert(joints)
        self.assertAlmostEqual(
            self._value(stage, 'turn', 'drive:angular:physics:maxForce'), 10.0)
        self.assertAlmostEqual(
            self._value(stage, 'slide', 'drive:linear:physics:maxForce'), 10.0)
        self.assertAlmostEqual(
            self._value(stage, 'turn', 'physxJoint:maxJointVelocity'),
            float(np.degrees(2.0)), places=3)
        self.assertAlmostEqual(
            self._value(stage, 'slide', 'physxJoint:maxJointVelocity'), 2.0)
        self.assertEqual(self.messages, [])

    def test_limits_can_be_left_out(self):
        joints = [('turn', 'revolute', None, {})]
        stage = self._convert(joints, effort_limits=False, velocity_limits=False)
        prim = stage.GetPrimAtPath('/robot/joints/turn')
        drive = UsdPhysics.DriveAPI(prim, 'angular')
        self.assertFalse(drive.GetMaxForceAttr().HasAuthoredValue())
        self.assertFalse(prim.HasAttribute('physxJoint:maxJointVelocity'))

    def test_zero_limit_means_unspecified(self):
        stage = self._convert(
            [('turn', 'revolute', None, {'effort': 0, 'velocity': 0})])
        prim = stage.GetPrimAtPath('/robot/joints/turn')
        drive = UsdPhysics.DriveAPI(prim, 'angular')
        self.assertFalse(drive.GetMaxForceAttr().HasAuthoredValue())
        self.assertFalse(prim.HasAttribute('physxJoint:maxJointVelocity'))

    def test_warns_when_the_effort_cannot_hold_the_links(self):
        # 0.1 kg, 0.05 m from a horizontal axis: 0.049 N m
        joints = [('turn', 'revolute', None, {'effort': 0.01})]
        self._convert(joints)
        self.assertEqual(len(self.messages), 1)
        self.assertIn('turn (0.01 < 0.049', self.messages[0])
        self._convert(joints, effort_limits=False)
        self.assertEqual(self.messages, [])

    def _assert_coupled(self, stage, joint, reference, gearing, offset):
        prim = stage.GetPrimAtPath('/robot/joints/' + joint)
        self.assertIn('PhysxMimicJointAPI:rotZ', _api_schemas(stage, joint))
        self.assertFalse(any(a.GetName().startswith('drive:')
                             for a in prim.GetAttributes()))
        prefix = 'physxMimicJoint:rotZ:'
        self.assertEqual(
            [p.pathString for p in
             prim.GetRelationship(prefix + 'referenceJoint').GetTargets()],
            ['/robot/joints/' + reference])
        np.testing.assert_allclose(
            [prim.GetAttribute(prefix + 'gearing').Get(),
             prim.GetAttribute(prefix + 'offset').Get()],
            [gearing, offset], rtol=1e-5)

    def test_mimic_joints_are_coupled(self):
        deg = float(np.degrees(1.0))
        stage = self._convert([
            ('turn', 'revolute', None, {}),
            ('slide', 'prismatic', None, {}),
            ('turn_turn', 'revolute', ('turn', -0.5, 0.1), {}),
            ('slide_turn', 'prismatic', ('turn', 0.02, 0.01), {}),
            ('turn_slide', 'revolute', ('slide', 3.0, 0.0), {}),
            ('slide_slide', 'prismatic', ('slide', 1.0, 0.0), {})])
        self._assert_coupled(stage, 'turn_turn', 'turn', 0.5, -0.1 * deg)
        self._assert_coupled(stage, 'slide_turn', 'turn', -0.02 / deg, -0.01)
        self._assert_coupled(stage, 'turn_slide', 'slide', -3.0 * deg, 0.0)
        self._assert_coupled(stage, 'slide_slide', 'slide', -1.0, 0.0)
        self.assertIn('PhysicsDriveAPI:angular', _api_schemas(stage, 'turn'))

    def test_mimic_of_a_mimic_follows_the_driven_joint(self):
        stage = self._convert([
            ('a', 'revolute', None, {}),
            ('b', 'revolute', ('a', 2.0, 0.1), {}),
            ('c', 'revolute', ('b', -3.0, 0.2), {})])
        # c = -3 (2 a + 0.1) + 0.2
        self._assert_coupled(stage, 'c', 'a', 6.0, float(np.degrees(0.1)))

    def test_mimic_home_follows_the_reference(self):
        joints = [('a', 'revolute', None, {}),
                  ('b', 'revolute', ('a', 2.0, 0.1), {})]
        stage = self._convert(joints, home_positions={'a': 0.2})
        self.assertAlmostEqual(
            self._value(stage, 'b', 'state:angular:physics:position'),
            float(np.degrees(0.5)), places=3)
        self.assertEqual(self.messages, [])
        stage = self._convert(joints, home_positions={'a': 0.2, 'b': 1.0})
        self.assertAlmostEqual(
            self._value(stage, 'b', 'state:angular:physics:position'),
            float(np.degrees(0.5)), places=3)
        self.assertTrue(any('is ignored' in m for m in self.messages))

    def test_mimic_that_cannot_be_coupled_warns_and_keeps_its_drive(self):
        for mimic in (('nothing', 1.0, 0.0), ('loop', 1.0, 0.0)):
            stage = self._convert([('loop', 'revolute', mimic, {})])
            self.assertEqual(len(self.messages), 1)
            self.assertIn('independent joint', self.messages[0])
            schemas = _api_schemas(stage, 'loop')
            self.assertIn('PhysicsDriveAPI:angular', schemas)
            self.assertNotIn('PhysxMimicJointAPI:rotZ', schemas)

    def test_mimic_is_rigid_unless_a_frequency_is_given(self):
        joints = [('a', 'revolute', None, {}),
                  ('b', 'revolute', ('a', 2.0, 0.0), {})]
        prefix = 'physxMimicJoint:rotZ:'
        for kwargs, expected in (({}, (0.0, 0.0)),
                                 ({'mimic_natural_frequency': 800.0}, (800.0, 1.0))):
            stage = self._convert(joints, **kwargs)
            self.assertEqual(
                (self._value(stage, 'b', prefix + 'naturalFrequency'),
                 self._value(stage, 'b', prefix + 'dampingRatio')), expected)
        with self.assertRaises(ValueError):
            self._convert(joints, mimic_natural_frequency=-1.0)

    def test_revolute_reference_gets_an_armature(self):
        joints = [('a', 'revolute', None, {}),
                  ('b', 'revolute', ('a', 2.0, 0.0), {})]
        stage = self._convert(joints)
        self.assertAlmostEqual(self._value(stage, 'a', 'physxJoint:armature'), 1e-3)
        self.assertIsNone(self._value(stage, 'b', 'physxJoint:armature'))
        stage = self._convert(joints, armature=0.01)
        self.assertAlmostEqual(self._value(stage, 'a', 'physxJoint:armature'), 0.01)

    def test_warns_about_a_strong_grip(self):
        def gripper(effort):
            return [('pinion', 'revolute', None, {'effort': effort}),
                    ('left', 'prismatic', ('pinion', 0.01, 0.0), {}),
                    ('right', 'prismatic', ('pinion', -0.01, 0.0), {})]
        self._convert(gripper(0.9))  # 45 N per finger
        self.assertEqual(self.messages, [])
        self._convert(gripper(2.0))
        self.assertEqual(len(self.messages), 1)
        self.assertIn('pinion (100 N)', self.messages[0])
        self._convert(gripper(2.0), effort_limits=False)
        self.assertEqual(self.messages, [])
        # a driven finger takes its share of its own effort
        self._convert([('left', 'prismatic', None, {'effort': 140}),
                       ('right', 'prismatic', ('left', 1.0, 0.0), {})])
        self.assertIn('left (70 N)', self.messages[0])

    def test_mimic_can_be_left_out(self):
        stage = self._convert([('a', 'revolute', None, {}),
                               ('b', 'revolute', ('a', 2.0, 0.1), {})], mimic=False)
        schemas = _api_schemas(stage, 'b')
        self.assertIn('PhysicsDriveAPI:angular', schemas)
        self.assertNotIn('PhysxMimicJointAPI:rotZ', schemas)


if __name__ == '__main__':
    unittest.main()

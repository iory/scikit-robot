import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy import testing

from skrobot.data import kuka_urdfpath
from skrobot.model import RobotModel
from skrobot.urdf import reparent_link
from skrobot.urdf import reparent_link_file


# 'b' hangs off a revolute chain with rotated joint frames; 'side' is a
# fixed, rotated branch of the base that 'b' gets moved under.
_URDF = """<?xml version="1.0"?>
<robot name="r">
  <link name="base"/>
  <link name="a"/>
  <link name="b"/>
  <link name="c"/>
  <link name="side"/>
  <joint name="j_a" type="revolute">
    <origin xyz="0.1 0 0.2" rpy="0.3 -0.2 0.5"/>
    <parent link="base"/><child link="a"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/>
  </joint>
  <joint name="j_b" type="revolute">
    <origin xyz="0 0.3 0.1" rpy="-0.4 0.6 0.1"/>
    <parent link="a"/><child link="b"/>
    <axis xyz="0 0.6 0.8"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/>
  </joint>
  <joint name="j_c" type="fixed">
    <origin xyz="0.05 0 0" rpy="0 0 0.7"/>
    <parent link="b"/><child link="c"/>
  </joint>
  <joint name="j_side" type="fixed">
    <origin xyz="-0.2 0.1 0.4" rpy="1.0 0.2 -0.8"/>
    <parent link="base"/><child link="side"/>
  </joint>
  <joint name="j_follow" type="revolute">
    <origin xyz="0 0 0.1"/>
    <parent link="c"/><child link="tip"/>
    <axis xyz="1 0 0"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/>
    <mimic joint="j_b" multiplier="2"/>
  </joint>
  <link name="tip"/>
</robot>"""


def _joint(root, name):
    return next(j for j in root.findall('joint') if j.get('name') == name)


def _model(urdf_string):
    return RobotModel.from_urdf(urdf_string)


def _world_poses(model):
    return {link.name: (link.worldpos().copy(), link.worldrot().copy())
            for link in model.link_list}


class TestReparentLink(unittest.TestCase):

    def _moved(self, *args, **kwargs):
        root = ET.fromstring(_URDF)
        reparent_link(root, *args, **kwargs)
        return root, ET.tostring(root, encoding='unicode')

    def assert_same_poses(self, before, after):
        self.assertEqual(set(before), set(after))
        for name, (pos, rot) in before.items():
            testing.assert_allclose(after[name][0], pos, atol=1e-9,
                                    err_msg=name)
            testing.assert_allclose(after[name][1], rot, atol=1e-9,
                                    err_msg=name)

    def test_neutral_poses_unchanged(self):
        root, moved = self._moved('b', 'side')
        joint = _joint(root, 'j_b')
        self.assertEqual(joint.find('parent').get('link'), 'side')
        # type, axis and limits are the joint's own business
        self.assertEqual(joint.get('type'), 'revolute')
        self.assertEqual(joint.find('axis').get('xyz'), '0 0.6 0.8')
        self.assertEqual(joint.find('limit').get('lower'), '-2')
        self.assert_same_poses(_world_poses(_model(_URDF)),
                               _world_poses(_model(moved)))

    def test_revolute_rotates_about_same_world_axis(self):
        _, moved = self._moved('b', 'side')
        original = _model(_URDF)
        reparented = _model(moved)
        angle = 0.9
        original.j_b.joint_angle(angle)
        reparented.j_b.joint_angle(angle)
        # the mimic follower must keep following, too
        self.assert_same_poses(_world_poses(original),
                               _world_poses(reparented))
        # sanity check: the angle really moved the subtree
        neutral = _world_poses(_model(_URDF))
        self.assertFalse(np.allclose(
            neutral['c'][0], _world_poses(reparented)['c'][0]))

    def test_old_ancestor_no_longer_carries_subtree(self):
        _, moved = self._moved('b', 'side')
        reparented = _model(moved)
        before = reparented.b.worldpos().copy()
        reparented.j_a.joint_angle(1.0)
        testing.assert_allclose(reparented.b.worldpos(), before, atol=1e-9)

    def test_rename_updates_mimic_reference(self):
        root, _ = self._moved('b', 'side', joint_name='side_to_b')
        self.assertEqual(_joint(root, 'side_to_b').find('child').get('link'),
                         'b')
        self.assertEqual(
            _joint(root, 'j_follow').find('mimic').get('joint'), 'side_to_b')

    def test_rename_collision_rejected(self):
        root = ET.fromstring(_URDF)
        with self.assertRaises(ValueError):
            reparent_link(root, 'b', 'side', joint_name='j_a')

    def test_rejections(self):
        cases = [
            ('a', 'a'),        # own parent
            ('a', 'c'),        # descendant: cycle
            ('a', 'tip'),      # deeper descendant: cycle
            ('base', 'side'),  # root has no parent joint
            ('nope', 'side'),  # unknown link
            ('b', 'nope'),     # unknown parent
        ]
        for link, parent in cases:
            root = ET.fromstring(_URDF)
            before = ET.tostring(root)
            with self.assertRaises(ValueError, msg=(link, parent)):
                reparent_link(root, link, parent)
            self.assertEqual(ET.tostring(root), before)

    def test_file_moves_in_order_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'in.urdf')
            with open(src, 'w') as f:
                f.write(_URDF)
            out = os.path.join(tmp, 'out.urdf')
            # the second move only works because the first one took 'b'
            # out from under 'a'
            names = reparent_link_file(
                src, [('b', 'side'), ('a', 'c', 'c_to_a')], out)
            self.assertEqual(names, ['j_b', 'c_to_a'])
            self.assert_same_poses(_world_poses(_model(_URDF)),
                                   _world_poses(_model(out)))

            cli_out = os.path.join(tmp, 'cli.urdf')
            result = subprocess.run(
                [sys.executable, '-m', 'skrobot.apps.reparent_urdf',
                 src, cli_out, '--move', 'b:side',
                 '--move', 'a:c:c_to_a'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(out) as f_lib, open(cli_out) as f_cli:
                self.assertEqual(f_lib.read(), f_cli.read())

            result = subprocess.run(
                [sys.executable, '-m', 'skrobot.apps.reparent_urdf',
                 src, os.path.join(tmp, 'bad.urdf'), '--move', 'a:c'],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('cycle', result.stderr)

    def test_real_robot_neutral_poses(self):
        urdf_path = kuka_urdfpath()
        original = _model(urdf_path)
        links = [link.name for link in original.link_list]
        # hang the last link directly off the second one
        with tempfile.TemporaryDirectory() as tmp:
            # mesh paths are relative to the URDF
            os.symlink(os.path.join(os.path.dirname(urdf_path), 'meshes'),
                       os.path.join(tmp, 'meshes'))
            out = os.path.join(tmp, 'out.urdf')
            reparent_link_file(urdf_path, [(links[-1], links[1])], out)
            self.assert_same_poses(_world_poses(original),
                                   _world_poses(_model(out)))

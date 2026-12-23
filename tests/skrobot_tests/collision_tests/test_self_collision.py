import math
import os
import tempfile
import unittest

import numpy as np

from skrobot.collision import is_fcl_available
from skrobot.collision import link_meshes
from skrobot.collision import moving_links
from skrobot.collision import SelfCollision
from skrobot.collision import sweep_limits
from skrobot.collision import touching_link_pairs


# A bar hinged 0.1 m up on a pedestal, with a separate pillar standing on the
# pedestal under the bar's reach.  Parent/child pairs are baseline-excluded,
# so the limit comes from the NON-adjacent bar-vs-pillar contact: the bar's
# lower edge (half thickness 0.01) meets the pillar top (z = 0.06) at
#   tan(theta) = (0.1 - 0.06 - 0.01) / 0.25  ->  theta ~ 6.8 deg.
# Tilting up is free (the pillar is below), so only the upper direction hits.
_URDF = """<?xml version="1.0"?>
<robot name="hinged_bar">
  <link name="base_link">
    <visual>
      <geometry><box size="0.1 0.1 0.1"/></geometry>
    </visual>
  </link>
  <link name="pillar">
    <visual>
      <origin xyz="0.25 0 0.03" rpy="0 0 0"/>
      <geometry><box size="0.04 0.04 0.06"/></geometry>
    </visual>
  </link>
  <link name="bar">
    <visual>
      <origin xyz="0.15 0 0" rpy="0 0 0"/>
      <geometry><box size="0.3 0.02 0.02"/></geometry>
    </visual>
  </link>
  <joint name="mount" type="fixed">
    <parent link="base_link"/>
    <child link="pillar"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="pitch" type="revolute">
    <parent link="base_link"/>
    <child link="bar"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>
  </joint>
</robot>
"""


# Two upright bars hinged 0.2 m apart; the right one mirrors the left, so both
# lean towards each other.  Their inner top corners meet half way, at
#   0.3 sin(theta) + 0.01 cos(theta) = 0.1  ->  theta ~ 17.55 deg.
# Neither bar can reach the base, so nothing but this contact limits them.
_COUPLED_URDF = """<?xml version="1.0"?>
<robot name="coupled_bars">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 -0.05" rpy="0 0 0"/>
      <geometry><box size="0.1 0.1 0.04"/></geometry>
    </visual>
  </link>
  <link name="left_bar">
    <visual>
      <origin xyz="0 0 0.15" rpy="0 0 0"/>
      <geometry><box size="0.02 0.02 0.3"/></geometry>
    </visual>
  </link>
  <link name="right_bar">
    <visual>
      <origin xyz="0 0 0.15" rpy="0 0 0"/>
      <geometry><box size="0.02 0.02 0.3"/></geometry>
    </visual>
  </link>
  <joint name="left" type="revolute">
    <parent link="base_link"/>
    <child link="left_bar"/>
    <origin xyz="-0.1 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>
  </joint>
  <joint name="right" type="revolute">
    <parent link="base_link"/>
    <child link="right_bar"/>
    <origin xyz="0.1 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>
    <mimic joint="left" multiplier="-1"/>
  </joint>
</robot>
"""


def _load_robot(urdf=_URDF):
    from skrobot.models.urdf import RobotModelFromURDF
    with tempfile.NamedTemporaryFile('w', suffix='.urdf',
                                     delete=False) as f:
        f.write(urdf)
        path = f.name
    try:
        return RobotModelFromURDF(urdf_file=path)
    finally:
        os.unlink(path)


@unittest.skipUnless(is_fcl_available(), 'python-fcl is not installed')
class TestSelfCollision(unittest.TestCase):

    def test_no_new_pairs_at_home(self):
        robot = _load_robot()
        sc = SelfCollision(robot, link_meshes(robot))
        self.assertEqual(sc.new_pairs(), set())

    def test_collision_detected_when_bar_dips(self):
        robot = _load_robot()
        meshes = link_meshes(robot)
        self.assertEqual(sorted(meshes), ['bar', 'base_link', 'pillar'])
        sc = SelfCollision(robot, meshes, hull=False)
        # adjacent (parent/child) pairs are baseline-excluded by design
        self.assertIn(frozenset(('base_link', 'bar')), sc.baseline)
        robot.pitch.joint_angle(math.radians(15.0))
        self.assertIn(frozenset(('bar', 'pillar')), sc.new_pairs())


@unittest.skipUnless(is_fcl_available(), 'python-fcl is not installed')
class TestTouchingLinkPairs(unittest.TestCase):

    def test_adjacent_pairs_and_not_the_apart_ones(self):
        robot = _load_robot()
        pairs = touching_link_pairs(robot)
        self.assertIn(('bar', 'base_link'), pairs)
        self.assertIn(('base_link', 'pillar'), pairs)
        # the bar is level, clear of the pillar below it
        self.assertNotIn(('bar', 'pillar'), pairs)

    def test_every_pose_counts_and_the_pose_is_restored(self):
        robot = _load_robot()
        robot.pitch.joint_angle(math.radians(-30.0))
        dipped = robot.angle_vector().copy()
        dipped[list(robot.joint_list).index(robot.pitch)] = math.radians(15.0)
        pairs = touching_link_pairs(robot, [np.zeros(len(dipped)), dipped])
        # the bar lies on the pillar in the second pose
        self.assertIn(('bar', 'pillar'), pairs)
        self.assertAlmostEqual(float(robot.pitch.joint_angle()), math.radians(-30.0))


@unittest.skipUnless(is_fcl_available(), 'python-fcl is not installed')
class TestSweepLimits(unittest.TestCase):

    def test_limit_found_near_analytic_angle(self):
        robot = _load_robot()
        result = sweep_limits(robot, link_meshes(robot),
                              step_deg=2.0, margin_deg=1.0)
        self.assertIn('pitch', result)
        limits = result['pitch']
        # the bar meets the pillar top at ~6.8 deg; the reported limit backs
        # off by the margin, so expect it inside (2, 6.8 + tol) degrees
        expected = math.atan((0.1 - 0.06 - 0.01) / 0.25)
        self.assertGreater(limits['upper'], math.radians(2.0))
        self.assertLess(limits['upper'], expected + math.radians(0.5))
        self.assertEqual(limits['hit_upper'], ('bar', 'pillar'))
        self.assertFalse(limits['continuous'])
        # the free direction swings far past the down-side limit
        self.assertLess(limits['lower'], -math.radians(90.0))
        # the sweep must restore the pre-call pose
        self.assertAlmostEqual(float(robot.pitch.joint_angle()), 0.0)

    def test_mimic_coupled_links_limit_each_other(self):
        robot = _load_robot(_COUPLED_URDF)
        result = sweep_limits(robot, link_meshes(robot),
                              step_deg=5, margin_deg=0.0)['left']
        self.assertEqual(result['hit_upper'], ('left_bar', 'right_bar'))
        self.assertAlmostEqual(math.degrees(result['upper']), 17.55, delta=1)
        self.assertIsNone(result['hit_lower'])
        self.assertFalse(result['continuous'])

    def test_coupled_links_limit_each_other_without_a_static_link(self):
        robot = _load_robot(_COUPLED_URDF)
        meshes = link_meshes(robot)
        del meshes['base_link']
        result = sweep_limits(robot, meshes,
                              step_deg=5, margin_deg=0.0)['left']
        self.assertAlmostEqual(math.degrees(result['upper']), 17.55, delta=1)

    def test_uncoupled_links_do_not_limit_each_other_beyond_home(self):
        robot = _load_robot(_COUPLED_URDF.replace(
            '<mimic joint="left" multiplier="-1"/>', ''))
        result = sweep_limits(robot, link_meshes(robot),
                              step_deg=5, margin_deg=0.0)['left']
        # the right bar stays upright, so the left one gets further
        self.assertGreater(math.degrees(result['upper']), 25)

    def test_moving_link_without_a_mesh_is_left_out(self):
        frame = """  <link name="tool_frame"/>
  <joint name="tool" type="fixed">
    <parent link="bar"/>
    <child link="tool_frame"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
  </joint>
</robot>"""
        plain = _load_robot()
        framed = _load_robot(_URDF.replace('</robot>', frame))
        self.assertIn('tool_frame', [ln.name for ln in framed.link_list])
        self.assertEqual(
            sweep_limits(framed, link_meshes(framed), step_deg=2),
            sweep_limits(plain, link_meshes(plain), step_deg=2))

    def test_parts_based_model_is_rejected(self):
        robot = _load_robot()
        meshes = link_meshes(robot)
        sc = SelfCollision(robot, meshes,
                           parts={'pillar': [meshes['pillar']]})
        with self.assertRaises(ValueError):
            sweep_limits(robot, meshes, sc=sc)

    def test_multi_dof_joints_are_kept_where_they_are(self):
        # The hinged bar of _URDF, carried on a planar and a floating joint.
        # Those have no single lower/upper, so they are not swept: they stay
        # at their coordinates and the bar's limit is the one it has on a
        # fixed pedestal.
        from skrobot.models.urdf import RobotModelFromURDF
        urdf = _URDF.replace(
            '<robot name="hinged_bar">',
            '<robot name="carried_bar">\n'
            '  <link name="world"/>\n  <link name="carriage"/>\n'
            '  <joint name="slide" type="planar">\n'
            '    <parent link="world"/><child link="carriage"/>\n'
            '    <axis xyz="0 0 1"/>\n  </joint>\n'
            '  <joint name="free" type="floating">\n'
            '    <parent link="carriage"/><child link="base_link"/>\n'
            '  </joint>')
        robot = RobotModelFromURDF(urdf=urdf)
        slide = np.array([0.3, -0.2, 0.5])
        free = np.array([0.1, 0.2, 0.3, 0.2, -0.1, 0.4])
        robot.slide.joint_angle(slide)
        robot.free.joint_angle(free)
        robot.pitch.joint_angle(-0.3)
        bar_pose = robot.bar.worldcoords().T()
        result = sweep_limits(robot, link_meshes(robot),
                              step_deg=2.0, margin_deg=1.0)
        self.assertEqual(['pitch'], sorted(result))
        expected = math.atan((0.1 - 0.06 - 0.01) / 0.25)
        self.assertGreater(result['pitch']['upper'], math.radians(2.0))
        self.assertLess(result['pitch']['upper'],
                        expected + math.radians(0.5))
        self.assertEqual(result['pitch']['hit_upper'], ('bar', 'pillar'))
        np.testing.assert_array_equal(robot.slide.joint_angle(), slide)
        np.testing.assert_array_equal(robot.free.joint_angle(), free)
        self.assertAlmostEqual(float(robot.pitch.joint_angle()), -0.3)
        np.testing.assert_allclose(robot.bar.worldcoords().T(), bar_pose,
                                   atol=1e-12)


_MIMIC_URDF = """<?xml version="1.0"?>
<robot name="mimic_pair">
  <link name="base_link"/>
  <link name="driver"/>
  <link name="driver_tip"/>
  <link name="follower"/>
  <link name="follower_tip"/>
  <joint name="drive" type="revolute">
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <parent link="base_link"/><child link="driver"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/>
  </joint>
  <joint name="drive_fix" type="fixed">
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <parent link="driver"/><child link="driver_tip"/>
  </joint>
  <joint name="follow" type="revolute">
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
    <parent link="base_link"/><child link="follower"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="1" velocity="1"/>
    <mimic joint="drive" multiplier="1"/>
  </joint>
  <joint name="follow_fix" type="fixed">
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <parent link="follower"/><child link="follower_tip"/>
  </joint>
</robot>"""


class TestMovingLinks(unittest.TestCase):
    """``moving_links`` must not be replaceable by a link-tree walk.

    A mimic follower is driven by a hook, not by an edge, so moving the driver
    moves the follower and everything below it -- none of which appears below
    the driver in the parent/child tree.  A sweep that decided which links move
    by descending that tree would freeze them at home and miss any collision
    they cause.
    """

    def _model(self):
        from skrobot.models.urdf import RobotModelFromURDF
        with tempfile.NamedTemporaryFile('w', suffix='.urdf',
                                         delete=False) as f:
            f.write(_MIMIC_URDF)
            path = f.name
        try:
            return RobotModelFromURDF(urdf_file=path)
        finally:
            os.unlink(path)

    def _descend(self, link, found=None):
        found = set() if found is None else found
        found.add(link.name)
        for child in link.child_links:
            self._descend(child, found)
        return found

    def test_reports_the_mimic_subtree_a_tree_walk_cannot_see(self):
        robot = self._model()
        drive = next(j for j in robot.joint_list if j.name == 'drive')
        links = {link.name: link for link in robot.link_list}

        moved = moving_links(drive, links, 0.4)
        self.assertEqual(moved,
                         {'driver', 'driver_tip', 'follower', 'follower_tip'})
        # not merely incomplete: a recursive descent CANNOT reach them, so
        # swapping the probe for a tree walk would silently under-report
        self.assertEqual(moved - self._descend(drive.child_link),
                         {'follower', 'follower_tip'})

    def test_restores_the_joint_it_probed(self):
        robot = self._model()
        drive = next(j for j in robot.joint_list if j.name == 'drive')
        links = {link.name: link for link in robot.link_list}
        drive.joint_angle(0.2)
        moving_links(drive, links, 0.4)
        self.assertAlmostEqual(float(drive.joint_angle()), 0.2)

    def test_a_link_only_rotating_on_the_axis_still_counts(self):
        """Comparing positions instead of full transforms would miss it."""
        robot = self._model()
        drive = next(j for j in robot.joint_list if j.name == 'drive')
        links = {link.name: link for link in robot.link_list}
        # 'driver' sits on the rotation axis: its origin does not translate
        before = links['driver'].worldcoords().T()[:3, 3].copy()
        moved = moving_links(drive, links, 0.4)
        drive.joint_angle(0.4)
        after = links['driver'].worldcoords().T()[:3, 3]
        drive.joint_angle(0.0)
        np.testing.assert_allclose(after, before, atol=1e-12)
        self.assertIn('driver', moved)


if __name__ == '__main__':
    unittest.main()

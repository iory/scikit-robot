"""URDF ``planar`` and ``floating`` joints load as multi-DoF joints."""

import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy import testing

from skrobot.coordinates import CascadedCoords
from skrobot.model import FloatingJoint
from skrobot.model import Link
from skrobot.model import PlanarJoint
from skrobot.models.urdf import RobotModelFromURDF
from skrobot.urdf import kinematic_tree


URDF = """<?xml version="1.0"?>
<robot name="multi_dof">
  <link name="base"/>
  <link name="slider_z"/>
  <link name="slider_y"/>
  <link name="slider_y_tip"/>
  <link name="body"/>
  <link name="tip"/>
  <joint name="planar_z" type="planar">
    <parent link="base"/>
    <child link="slider_z"/>
    <origin xyz="0.1 0 0" rpy="0 0 0.3"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="planar_y" type="planar">
    <parent link="base"/>
    <child link="slider_y"/>
    <origin xyz="0 0.2 0" rpy="0.1 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>
  <joint name="planar_y_tip" type="fixed">
    <parent link="slider_y"/>
    <child link="slider_y_tip"/>
    <origin xyz="0.3 0 0.1" rpy="0 0 0"/>
  </joint>
  <joint name="float" type="floating">
    <parent link="base"/>
    <child link="body"/>
    <origin xyz="0 0 0.5" rpy="0.2 0.1 0"/>
    <axis xyz="0 1 0"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="body"/>
    <child link="tip"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def rot(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k \
        + (1 - np.cos(angle)) * np.dot(k, k)


def transform(r=None, p=None):
    t = np.eye(4)
    if r is not None:
        t[:3, :3] = r
    if p is not None:
        t[:3, 3] = p
    return t


def origin(xyz, rpy):
    r = np.dot(rot([0, 0, 1], rpy[2]),
               np.dot(rot([0, 1, 0], rpy[1]), rot([1, 0, 0], rpy[0])))
    return transform(r, xyz)


def world(link):
    return link.worldcoords().T()


class TestUrdfMultiDofJoints(unittest.TestCase):

    def setUp(self):
        self.robot = RobotModelFromURDF(urdf=URDF)

    def test_joint_classes(self):
        r = self.robot
        self.assertIsInstance(r.planar_z, PlanarJoint)
        self.assertIsInstance(r.planar_y, PlanarJoint)
        self.assertIsInstance(r.float, FloatingJoint)
        testing.assert_array_equal(r.planar_z.normal, [0, 0, 1])
        testing.assert_array_equal(r.planar_y.normal, [0, 1, 0])
        self.assertEqual(['planar_z', 'planar_y', 'float', 'elbow'],
                         r.joint_names)

    def test_angle_vector_layout(self):
        r = self.robot
        self.assertEqual(3 + 3 + 6 + 1, len(r.angle_vector()))
        self.assertEqual(13, len(r.joint_min_angles))
        self.assertEqual(13, len(r.joint_max_angles))
        self.assertTrue(np.all(np.isinf(r.joint_min_angles[:12])))
        testing.assert_array_equal([-1, 1], [r.joint_min_angles[12],
                                             r.joint_max_angles[12]])
        av = np.arange(1, 14, dtype=np.float64) * 0.05
        r.angle_vector(av)
        testing.assert_allclose(r.angle_vector(), av, atol=1e-6)
        testing.assert_allclose(r.planar_y.joint_angle(), av[3:6])
        testing.assert_allclose(r.float.joint_angle(), av[6:12])
        self.assertAlmostEqual(float(r.elbow.joint_angle()), av[12])

    def test_planar_z_pose(self):
        r = self.robot
        x, y, theta = 0.3, -0.2, 0.7
        r.planar_z.joint_angle([x, y, theta])
        expected = np.dot(origin([0.1, 0, 0], [0, 0, 0.3]),
                          transform(rot([0, 0, 1], theta), [x, y, 0]))
        testing.assert_allclose(world(r.slider_z), expected, atol=1e-10)

    def test_planar_non_z_normal_pose(self):
        # normal y: the shortest rotation taking z onto y takes x to x
        # and y to -z, so u = x, v = -z.
        r = self.robot
        u, v, theta = 0.3, -0.2, 0.7
        r.planar_y.joint_angle([u, v, theta])
        expected = np.dot(
            origin([0, 0.2, 0], [0.1, 0, 0]),
            transform(rot([0, 1, 0], theta), [u, 0, -v]))
        testing.assert_allclose(world(r.slider_y), expected, atol=1e-10)
        # the motion stays in the plane normal to the URDF axis
        world_normal = r.planar_y.world_axis
        start = origin([0, 0.2, 0], [0.1, 0, 0])
        testing.assert_allclose(world_normal, start[:3, 1], atol=1e-10)
        testing.assert_allclose(
            np.dot(r.slider_y.worldpos() - start[:3, 3], world_normal), 0.0,
            atol=1e-10)

    def test_planar_basis_is_right_handed(self):
        for normal in ([0, 1, 0], [1, 0, 0], [0, 0, -1], [1, 2, -3]):
            u, v, n = (np.asarray(a) for a in PlanarJoint(
                normal=normal, child_link=Link()).axis)
            testing.assert_allclose(np.cross(u, v), n, atol=1e-12)
            testing.assert_allclose(
                n, np.asarray(normal) / np.linalg.norm(normal), atol=1e-12)
        u, v, _ = PlanarJoint(normal=[0, 0, -1],
                              child_link=Link()).axis
        testing.assert_allclose([u, v], [[1, 0, 0], [0, -1, 0]])

    def test_floating_pose(self):
        r = self.robot
        q = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]
        r.float.joint_angle(q)
        expected = np.dot(
            origin([0, 0, 0.5], [0.2, 0.1, 0]),
            transform(np.dot(rot([1, 0, 0], q[3]),
                             np.dot(rot([0, 1, 0], q[4]),
                                    rot([0, 0, 1], q[5]))),
                      q[:3]))
        testing.assert_allclose(world(r.body), expected, atol=1e-10)
        r.elbow.joint_angle(0.5)
        expected_tip = np.dot(
            expected, transform(rot([0, 0, 1], 0.5), [0, 0, 0.2]))
        testing.assert_allclose(world(r.tip), expected_tip, atol=1e-10)

    def test_planar_non_z_jacobian(self):
        r = self.robot
        joint, tip = r.planar_y, r.slider_y_tip
        q0 = np.array([0.1, 0.2, 0.3])
        joint.joint_angle(q0)
        jac = r.calc_jacobian_from_link_list(
            tip, [r.slider_y], transform_coords=r.base)
        pos0 = tip.worldpos().copy()
        rot0 = tip.worldrot().copy()
        eps = 1e-7
        numeric = np.zeros((6, 3))
        for i in range(3):
            q = q0.copy()
            q[i] += eps
            joint.joint_angle(q)
            numeric[:3, i] = (tip.worldpos() - pos0) / eps
            d = np.dot(tip.worldrot(), rot0.T)
            numeric[3:, i] = np.array(
                [d[2, 1] - d[1, 2], d[0, 2] - d[2, 0],
                 d[1, 0] - d[0, 1]]) / (2 * eps)
            joint.joint_angle(q0)
        testing.assert_allclose(jac, numeric, atol=1e-5)

    def test_save_keeps_planar_axis(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'robot.urdf')
            self.robot.urdf_robot_model.save(path)
            axes = {j.get('name'): j.find('axis')
                    for j in ET.parse(path).getroot().findall('joint')}
            testing.assert_allclose(
                np.fromstring(axes['planar_y'].get('xyz'), sep=' '),
                [0, 1, 0])
            reloaded = RobotModelFromURDF(urdf_file=path)
        testing.assert_array_equal(reloaded.planar_y.normal, [0, 1, 0])
        av = np.linspace(-0.4, 0.4, 13)
        self.robot.angle_vector(av)
        reloaded.angle_vector(av)
        for name in ('slider_z', 'slider_y', 'body', 'tip'):
            testing.assert_allclose(
                world(getattr(reloaded, name)),
                world(getattr(self.robot, name)), atol=1e-6)

    def test_tree_shows_planar_normal(self):
        text = kinematic_tree(self.robot)
        self.assertIn('[planar [0, 1, 0]] slider_y', text)
        self.assertIn('[floating] body', text)
        # world=True reads each joint's world axis: the normal, turned by
        # the joint origin's roll of 0.1 rad about x
        text = kinematic_tree(self.robot, world=True)
        self.assertIn('[planar [0, 0.995, 0.1]] slider_y', text)
        self.assertIn('[floating] body', text)

    def test_mimic_of_multi_dof_joint_is_rejected(self):
        mimic = URDF.replace('<limit lower="-1"', (
            '<mimic joint="planar_z" multiplier="1" offset="0"/>\n'
            '    <limit lower="-1"'))
        with self.assertRaisesRegex(ValueError, 'degrees of freedom'):
            RobotModelFromURDF(urdf=mimic)

    def _poses(self):
        return [(link.worldpos().copy(), link.worldrot().copy())
                for link in self.robot.link_list]

    def test_batch_ik_through_the_floating_joint(self):
        """The floating joint in the chain is solved for, and the model
        is left as it was."""
        r = self.robot
        ee = CascadedCoords(parent=r.tip, pos=(0.1, 0, 0))
        rng = np.random.default_rng(0)
        targets = []
        for _ in range(4):
            r.float.joint_angle(rng.normal(size=6) * 0.4)
            r.elbow.joint_angle(rng.uniform(-0.8, 0.8))
            targets.append(ee.copy_worldcoords())
        r.angle_vector(np.zeros(13))
        before, poses = r.angle_vector().copy(), self._poses()
        for multi_ee in (False, True):
            for link_list in ([r.body, r.tip], None):
                if multi_ee:
                    solutions, success, _ = r.batch_inverse_kinematics(
                        [targets], move_target=[ee],
                        link_list=None if link_list is None
                        else [link_list], stop=100, backend='numpy')
                else:
                    solutions, success, _ = r.batch_inverse_kinematics(
                        targets, move_target=ee, link_list=link_list,
                        stop=100)
                self.assertTrue(all(success))
                testing.assert_array_equal(r.angle_vector(), before)
                for (p0, r0), (p1, r1) in zip(poses, self._poses()):
                    testing.assert_array_equal(p0, p1)
                    testing.assert_array_equal(r0, r1)
                for solution, target in zip(solutions, targets):
                    r.angle_vector(solution)
                    testing.assert_allclose(ee.worldpos(),
                                            target.worldpos(), atol=1e-3)
                    testing.assert_allclose(ee.worldrot(),
                                            target.worldrot(), atol=1e-2)
                r.angle_vector(before)

    def test_batch_ik_through_a_tilted_planar_joint(self):
        r = self.robot
        tip = r.slider_y_tip
        rng = np.random.default_rng(1)
        targets = []
        for _ in range(3):
            r.planar_y.joint_angle(rng.normal(size=3) * 0.3)
            targets.append(tip.copy_worldcoords())
        r.angle_vector(np.zeros(13))
        solutions, success, _ = r.batch_inverse_kinematics(
            targets, move_target=tip, link_list=[r.slider_y], stop=100)
        self.assertTrue(all(success))
        for solution, target in zip(solutions, targets):
            r.angle_vector(solution)
            testing.assert_allclose(tip.worldpos(), target.worldpos(),
                                    atol=1e-3)
            testing.assert_allclose(tip.worldrot(), target.worldrot(),
                                    atol=1e-2)

    def test_angle_vector_index(self):
        r = self.robot
        self.assertEqual(
            [0, 3, 6, 12],
            [r.angle_vector_index(j) for j in r.joint_list])
        with self.assertRaises(ValueError):
            r.angle_vector_index(PlanarJoint(parent_link=Link(),
                                             child_link=Link()))

    def _solve_elbow(self, multi_ee):
        """Batch IK for the elbow, with the floating joint above it."""
        r = self.robot
        r.float.joint_angle([0.1, 0.2, 0.0, 0.3, -0.2, 0.1])
        ee = CascadedCoords(parent=r.tip, pos=(0.1, 0, 0))
        r.elbow.joint_angle(0.5)
        target = ee.copy_worldcoords()
        r.elbow.joint_angle(0.0)
        before = r.angle_vector().copy()
        if multi_ee:
            solutions, success, _ = r.batch_inverse_kinematics(
                [[target]], move_target=[ee], link_list=[[r.tip]],
                rotation_mask=False, stop=50, backend='numpy')
        else:
            solutions, success, _ = r.batch_inverse_kinematics(
                [target], move_target=ee, link_list=[r.tip],
                rotation_mask=False, stop=50)
        return before, solutions[0], success[0], ee, target

    def test_batch_ik_puts_the_solution_at_the_joints_entries(self):
        """The chain's angle goes to its angle-vector entry, not to its
        position in joint_list, which a floating joint before it shifts."""
        r = self.robot
        for multi_ee in (False, True):
            before, solution, success, ee, target = \
                self._solve_elbow(multi_ee)
            self.assertTrue(success)
            k = r.angle_vector_index(r.elbow)
            # Solved to the IK tolerance (1 mm at 0.1 m from the elbow),
            # so near 0.5; the bug left this entry at 0.
            self.assertAlmostEqual(0.5, float(solution[k]), delta=0.02)
            testing.assert_allclose(np.delete(solution, k),
                                    np.delete(before, k), atol=1e-6)
            r.angle_vector(solution)
            testing.assert_allclose(ee.worldpos(), target.worldpos(),
                                    atol=2e-3)


if __name__ == '__main__':
    unittest.main()

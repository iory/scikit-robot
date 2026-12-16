"""Interfaces and viewers given a model with planar / floating joints.

Such a URDF loads its planar and floating joints as multi-DoF joints,
which take 3 and 6 entries of ``robot.angle_vector()``. The consumers
that only handle single-DoF joints must either work around them or say
so by name, not fail on a shape mismatch.
"""

import contextlib
import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy import testing
import pytest

from skrobot.interfaces.fake import FakeRobotInterface
from skrobot.models.urdf import RobotModelFromURDF


# Two planar joints, a floating joint, then a revolute elbow: the elbow's
# entry is at angle-vector index 12 but joint_list index 3.
URDF = """<?xml version="1.0"?>
<robot name="multi_dof">
  <link name="base"/>
  <link name="slider_z"/>
  <link name="slider_y"/>
  <link name="body"/>
  <link name="tip"/>
  <joint name="planar_z" type="planar">
    <parent link="base"/>
    <child link="slider_z"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="planar_y" type="planar">
    <parent link="base"/>
    <child link="slider_y"/>
    <axis xyz="0 1 0"/>
  </joint>
  <joint name="float" type="floating">
    <parent link="base"/>
    <child link="body"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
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

_INERTIAL = ('<inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" '
             'izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>')


def _urdf_with_masses():
    return re.sub(r'<link name="([^"]+)"/>',
                  r'<link name="\1">' + _INERTIAL + '</link>', URDF)


class TestFakeInterface(unittest.TestCase):

    def setUp(self):
        self.robot = RobotModelFromURDF(urdf=URDF)
        self.robot.float.joint_angle([0.1, 0.2, 0.3, 0.0, 0.0, 0.1])
        self.ri = FakeRobotInterface(self.robot)

    def test_default_controller_holds_the_single_dof_joints(self):
        self.assertEqual({'default_controller': ['elbow']},
                         self.ri.controllers)

    def test_angle_vectors_are_laid_out_as_the_model(self):
        r, ri = self.robot, self.ri
        av = ri.angle_vector()
        self.assertEqual(r.angle_vector().shape, av.shape)
        # the floating joint is read from the model, not nan
        testing.assert_allclose(av[6:12], r.float.joint_angle())

    def test_round_trip_through_the_model(self):
        r, ri = self.robot, self.ri
        goal = r.angle_vector().copy()
        k = r.angle_vector_index(r.elbow)
        goal[k] = 0.4
        goal[6:12] = 9.0  # not commanded: ignored
        ri.angle_vector(goal, 1.0)
        ri.wait_interpolation()
        measured = ri.angle_vector()
        self.assertAlmostEqual(0.4, measured[k])
        r.angle_vector(measured)
        self.assertAlmostEqual(0.4, r.elbow.joint_angle())
        testing.assert_allclose(r.float.joint_angle(),
                                [0.1, 0.2, 0.3, 0.0, 0.0, 0.1])

    def test_a_vector_of_the_old_length_is_refused(self):
        with self.assertRaisesRegex(ValueError, r'shape \(13,\)'):
            self.ri.angle_vector(np.zeros(4), 1.0)

    def test_outside_limits_reads_the_elbow_entry(self):
        av = self.robot.angle_vector().copy()
        av[self.robot.angle_vector_index(self.robot.elbow)] = 2.0
        self.assertEqual(['elbow'], list(self.ri.outside_limits(av)))


class TestMujoco(unittest.TestCase):
    """A planar / floating joint is one unactuated MJCF joint per DoF."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, 'multi_dof.urdf')
        with open(self.path, 'w') as f:
            f.write(_urdf_with_masses())

    def test_mjcf_joints(self):
        from skrobot.urdf import urdf_to_mjcf
        from skrobot.utils.mjcf_converter import mjcf_joint_names
        out = os.path.join(self.tmp, 'out.xml')
        urdf_to_mjcf(self.path, out, home={'float': [0, 0, 0.1, 0, 0, 0.2],
                                           'elbow': 0.3})
        root = ET.parse(out).getroot()
        joints = {j.get('name'): j for j in root.iter('joint')}
        names = mjcf_joint_names('float', 'floating')
        self.assertEqual(['float__{}'.format(k) for k in range(6)], names)
        self.assertEqual(['slide'] * 3 + ['hinge'] * 3,
                         [joints[n].get('type') for n in names])
        # the plane normal +y: u, v in the xz plane, the hinge about y
        planar_y = [joints['planar_y__{}'.format(k)] for k in range(3)]
        testing.assert_allclose(
            [float(x) for x in planar_y[2].get('axis').split()], [0, 1, 0])
        # not actuated
        actuated = {a.get('joint') for a in root.iter('position')}
        self.assertEqual({'elbow'}, actuated)
        # the home keyframe spreads the floating joint's 6 values
        qpos = [float(x) for x in root.find('keyframe/key').get('qpos')
                .split()]
        self.assertEqual(3 + 3 + 6 + 1, len(qpos))
        testing.assert_allclose(qpos[6:], [0, 0, 0.1, 0, 0, 0.2, 0.3])

    def test_simulation_matches_the_model(self):
        mujoco = pytest.importorskip('mujoco')
        from skrobot.interfaces import MujocoRobotInterface
        robot = RobotModelFromURDF(urdf_file=self.path)
        ri = MujocoRobotInterface(robot, urdf_path=self.path)
        self.assertEqual(robot.angle_vector().shape, ri.angle_vector().shape)
        rng = np.random.default_rng(0)
        for _ in range(10):
            av = robot.angle_vector().copy()
            av[:12] = rng.normal(size=12) * 0.5
            robot.angle_vector(av)
            ri.reset(robot.angle_vector())
            for link in robot.link_list:
                body = mujoco.mj_name2id(
                    ri.model, mujoco.mjtObj.mjOBJ_BODY, link.name)
                testing.assert_allclose(ri.data.xpos[body], link.worldpos(),
                                        atol=1e-9, err_msg=link.name)
                testing.assert_allclose(
                    ri.data.xmat[body].reshape(3, 3), link.worldrot(),
                    atol=1e-9, err_msg=link.name)

    def test_the_elbow_is_commanded_and_the_base_is_passive(self):
        pytest.importorskip('mujoco')
        from skrobot.interfaces import MujocoRobotInterface
        robot = RobotModelFromURDF(urdf_file=self.path)
        ri = MujocoRobotInterface(robot, urdf_path=self.path,
                                  gravity_compensation=False)
        ri.reset(np.zeros(13))
        k = robot.angle_vector_index(robot.elbow)
        goal = np.zeros(13)
        goal[k] = 0.6
        goal[6:12] = 1.0  # not commanded: ignored
        ri.angle_vector(goal, 0.5)
        ri.wait_interpolation()
        av = ri.angle_vector()
        self.assertAlmostEqual(0.6, av[k], places=2)
        # the floating joint falls under gravity
        self.assertLess(av[8], -0.5)


class _Slider(object):

    def __init__(self, label, min, max, step, initial_value):
        self.label = label
        self.min = min
        self.max = max
        self.value = initial_value
        self.callbacks = []

    def on_update(self, callback):
        self.callbacks.append(callback)

    def set(self, value):
        self.value = value
        for callback in self.callbacks:
            callback(None)


class _Gui(object):

    def __init__(self):
        self.sliders = []

    def add_folder(self, name, expand_by_default=True):
        return contextlib.nullcontext()

    def add_slider(self, label, min, max, step, initial_value):
        slider = _Slider(label, min, max, step, initial_value)
        self.sliders.append(slider)
        return slider


class _Server(object):

    def __init__(self):
        self.gui = _Gui()


class TestViserSliders(unittest.TestCase):

    def setUp(self):
        pytest.importorskip('viser')
        from skrobot.viewers import ViserViewer
        viewer = ViserViewer.__new__(ViserViewer)
        viewer._server = _Server()
        viewer._multi_dof_sliders = {}
        viewer._updating_from_ik = False
        viewer._updating_slider_limits = False
        viewer.redraw = lambda: None
        viewer._sync_ik_targets = lambda rid: None
        viewer._update_all_manipulability_ellipses = lambda rid: None
        viewer._update_dynamic_joint_limits = lambda rid: None
        viewer._ik_update_guard = contextlib.nullcontext
        viewer._joint_sliders = {}
        self.viewer = viewer
        self.robot = RobotModelFromURDF(urdf=URDF)

    def test_one_slider_per_degree_of_freedom(self):
        joint = self.robot.float
        self.viewer._add_multi_dof_sliders(joint, 'float', id(self.robot))
        sliders = self.viewer._multi_dof_sliders['float'][1]
        self.assertEqual(6, len(sliders))
        # unlimited: translation +-2 m, rotation +-2 pi around the value
        self.assertAlmostEqual(-2.0, sliders[0].min)
        self.assertAlmostEqual(2 * np.pi, sliders[5].max)

        sliders[4].set(0.3)
        testing.assert_allclose(joint.joint_angle(), [0, 0, 0, 0, 0.3, 0])

    def test_sliders_follow_the_model(self):
        joint = self.robot.planar_y
        self.viewer._add_multi_dof_sliders(joint, 'planar_y', id(self.robot))
        self.viewer._robot_models = {id(self.robot): self.robot}
        joint.joint_angle([0.1, -0.2, 0.3])
        self.viewer._sync_joint_sliders(id(self.robot))
        testing.assert_allclose(
            [s.value for s in self.viewer._multi_dof_sliders['planar_y'][1]],
            [0.1, -0.2, 0.3])


if __name__ == '__main__':
    unittest.main()

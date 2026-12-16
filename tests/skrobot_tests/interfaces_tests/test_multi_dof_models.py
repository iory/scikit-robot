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


class TestSimulatorsRefuseByName(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, 'multi_dof.urdf')
        with open(self.path, 'w') as f:
            f.write(_urdf_with_masses())

    def test_mjcf_converter(self):
        from skrobot.urdf import urdf_to_mjcf
        with self.assertRaisesRegex(ValueError, "'planar_z'.*'planar'"):
            urdf_to_mjcf(self.path, os.path.join(self.tmp, 'out.xml'))

    def test_mujoco_interface(self):
        pytest.importorskip('mujoco')
        from skrobot.interfaces import MujocoRobotInterface
        robot = RobotModelFromURDF(urdf_file=self.path)
        with self.assertRaisesRegex(ValueError, 'planar_z.*float'):
            MujocoRobotInterface(robot, urdf_path=self.path)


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

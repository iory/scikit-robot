import math

import pytest

from skrobot.urdf.ros_config import collision_reach
from skrobot.urdf.ros_config import gz_spawn_height
from skrobot.urdf.ros_config import lowest_collision_height


# A base box centred on the root origin and an arm 0.1 m above it whose
# 0.2 m box points straight down at the zero pose.
ARM_URDF = """<?xml version="1.0"?>
<robot name="arm">
  <link name="base">
    <collision><geometry><box size="0.1 0.1 0.04"/></geometry></collision>
  </link>
  <link name="arm">
    <collision>
      <origin xyz="0 0 -0.1"/>
      <geometry><box size="0.02 0.02 0.2"/></geometry>
    </collision>
  </link>
  <joint name="j" type="{joint_type}">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.1"/>
    <axis xyz="1 0 0"/>
    {limit}
  </joint>
</robot>
"""


def _write(tmp_path, joint_type="revolute",
           limit='<limit lower="-3" upper="3" effort="1" velocity="1"/>'):
    path = tmp_path / "arm.urdf"
    path.write_text(ARM_URDF.format(joint_type=joint_type, limit=limit))
    return path


def test_zero_pose_lowest_point(tmp_path):
    path = _write(tmp_path)
    # the arm hangs from z=0.1 down to z=-0.1
    assert lowest_collision_height(path) == pytest.approx(-0.1)
    assert gz_spawn_height(path, clearance=0.01) == pytest.approx(0.11)


def test_any_pose_bounds_every_joint_value(tmp_path):
    path = _write(tmp_path)
    # joint offset 0.1 plus the farthest arm corner from the joint
    expected = 0.1 + math.sqrt(0.01 ** 2 * 2 + 0.2 ** 2)
    assert collision_reach(path) == pytest.approx(expected)
    # spawned this high, no arm angle reaches the ground
    z = gz_spawn_height(path, clearance=0.01, any_pose=True)
    assert z >= expected + 0.01
    assert z == pytest.approx(expected + 0.01, abs=1e-4)


def test_prismatic_travel_is_added(tmp_path):
    path = _write(tmp_path, joint_type="prismatic",
                  limit='<limit lower="-0.05" upper="0.3" effort="1" velocity="1"/>')
    assert collision_reach(path) == pytest.approx(
        0.1 + 0.3 + math.sqrt(0.01 ** 2 * 2 + 0.2 ** 2))


@pytest.mark.parametrize("joint_type,limit", [
    ("floating", ""),
    ("planar", ""),
    ("prismatic", ""),
])
def test_unbounded_motion_is_rejected(tmp_path, joint_type, limit):
    with pytest.raises(ValueError):
        collision_reach(_write(tmp_path, joint_type=joint_type, limit=limit))


# The same world geometry twice: a 0.2 m box hanging from a revolute
# joint, carried by a fixed link whose frame sits either at the joint or
# 0.3 m away from it (with the box's collision origin compensating).
FIXED_URDF = """<?xml version="1.0"?>
<robot name="fixed">
  <link name="base"/>
  <link name="mount">
    <collision>
      <origin xyz="{back} 0 0"/>
      <geometry><box size="0.02 0.02 0.02"/></geometry>
    </collision>
  </link>
  <link name="arm">
    <collision>
      <origin xyz="0 0 -0.1"/>
      <geometry><box size="0.02 0.02 0.2"/></geometry>
    </collision>
  </link>
  <joint name="f" type="fixed">
    <parent link="base"/><child link="mount"/>
    <origin xyz="{shift} 0 0.1"/>
  </joint>
  <joint name="j" type="revolute">
    <parent link="mount"/><child link="arm"/>
    <origin xyz="{back} 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def test_fixed_link_frame_does_not_change_reach():
    at_joint = FIXED_URDF.format(shift=0.0, back=0.0)
    shifted = FIXED_URDF.format(shift=0.3, back=-0.3)
    assert collision_reach(at_joint) == pytest.approx(collision_reach(shifted))
    assert collision_reach(at_joint) == pytest.approx(
        0.1 + math.sqrt(0.01 ** 2 * 2 + 0.2 ** 2))


def test_text_with_mesh_loader():
    """A description not on disk: XML text, meshes from a callable."""
    import numpy as np

    urdf = """<robot name="m">
      <link name="base">
        <collision><geometry><mesh filename="package://p/meshes/a.stl"
            scale="0.001 0.001 0.001"/></geometry></collision>
      </link>
    </robot>"""
    seen = []

    def loader(filename):
        seen.append(filename)
        return np.array([[0, 0, -50.0], [0, 0, 10.0]])   # millimetres

    assert lowest_collision_height(urdf, mesh_loader=loader) == pytest.approx(-0.05)
    assert gz_spawn_height(urdf, clearance=0.01, mesh_loader=loader) == pytest.approx(0.06)
    assert seen[0] == "package://p/meshes/a.stl"

"""Tests for the gz sim helpers: launch generator, bridge config, plugin lint."""

import ast
import xml.etree.ElementTree as ET

import pytest
import yaml

from skrobot.urdf.ros_config import build_ros2_control_elements
from skrobot.urdf.ros_config import generate_gz_sim_launch
from skrobot.urdf.ros_config import generate_ros_gz_bridge_yaml
from skrobot.urdf.ros_config import GZ_HARDWARE_PLUGIN
from skrobot.urdf.ros_config import GZ_LINT_ERROR
from skrobot.urdf.ros_config import GZ_LINT_WARNING
from skrobot.urdf.ros_config import gz_release_for_ros_distro
from skrobot.urdf.ros_config import gz_ros2_control_xacro_conditional
from skrobot.urdf.ros_config import GzBridgeTopic
from skrobot.urdf.ros_config import lint_gz_plugins
from skrobot.urdf.ros_config import lint_gz_system_plugin
from skrobot.urdf.ros_config import lint_ros2_control_hardware_plugin
from skrobot.urdf.ros_config import write_gz_sim_launch


def _constants(launch_text):
    """Module-level UPPER_CASE constants of a generated launch file."""
    return {node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(launch_text).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.isupper()}


def _xacro_launch(**kwargs):
    args = dict(package_name="demo_pkg", robot_name="demo",
                description_file="urdf/demo_control.urdf.xacro",
                xacro_args={"plugin": GZ_HARDWARE_PLUGIN},
                controllers=("joint_state_broadcaster", "joint_trajectory_controller"))
    args.update(kwargs)
    return generate_gz_sim_launch(**args)


def test_launch_constants_carry_the_arguments():
    text = _xacro_launch(spawn_pose=(1, 2, 0.5, 0, 0, 1.57), world="/w/shop.sdf")
    constants = _constants(text)
    assert constants["PACKAGE_NAME"] == "demo_pkg"
    assert constants["ROBOT_NAME"] == "demo"
    assert constants["DESCRIPTION_FILE"] == "urdf/demo_control.urdf.xacro"
    assert constants["XACRO_ARGS"] == {"plugin": GZ_HARDWARE_PLUGIN}
    assert constants["CONTROLLERS"] == ["joint_state_broadcaster", "joint_trajectory_controller"]
    assert constants["SPAWN_POSE"] == (1.0, 2.0, 0.5, 0.0, 0.0, 1.57)
    assert constants["WORLD"] == "/w/shop.sdf"
    assert constants["BRIDGE_CONFIG"] == "config/ros_gz_bridge.yaml"
    assert constants["RVIZ_CONFIG"] is None
    assert "plugin:=" in ast.get_docstring(ast.parse(text))


def test_controllers_start_on_create_exit_not_on_a_timer():
    tree = ast.parse(_xacro_launch())
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "OnProcessExit" in names
    assert "TimerAction" not in names


def test_after_controllers_launch_is_included_on_spawner_exit():
    text = _xacro_launch(after_controllers_launch="launch/move_group.launch.py")
    assert _constants(text)["AFTER_CONTROLLERS_LAUNCH"] == "launch/move_group.launch.py"
    assert _constants(_xacro_launch())["AFTER_CONTROLLERS_LAUNCH"] is None
    assert "_on_spawner_exit" in text


def test_plain_urdf_launch():
    text = generate_gz_sim_launch("p", "r", "config/r.urdf", rviz_config="config/r.rviz")
    constants = _constants(text)
    assert constants["XACRO_ARGS"] == {}
    assert constants["CONTROLLERS"] == ["joint_state_broadcaster"]
    assert constants["RVIZ_CONFIG"] == "config/r.rviz"


def test_quotes_in_names_stay_valid_python():
    constants = _constants(generate_gz_sim_launch("p", "it's", "config/r.urdf"))
    assert constants["ROBOT_NAME"] == "it's"


@pytest.mark.parametrize("kwargs", [
    dict(description_file="urdf/r.urdf", xacro_args={"plugin": "x"}),
    dict(xacro_args={"gui": "true"}),
    dict(spawn_pose=(0, 0, 1)),
])
def test_launch_rejects_inconsistent_arguments(kwargs):
    with pytest.raises(ValueError):
        _xacro_launch(**kwargs)


def test_write_gz_sim_launch(tmp_path):
    path = write_gz_sim_launch(tmp_path / "launch" / "gz.launch.py",
                               package_name="p", robot_name="r", description_file="config/r.urdf")
    assert _constants(path.read_text())["PACKAGE_NAME"] == "p"


def test_bridge_yaml_always_has_clock_first():
    imu = GzBridgeTopic("/imu", "sensor_msgs/msg/Imu", "gz.msgs.IMU", "GZ_TO_ROS",
                        gz_topic_name="/world/default/imu", lazy=True)
    entries = yaml.safe_load(generate_ros_gz_bridge_yaml([imu]))
    assert entries[0] == {"ros_topic_name": "/clock", "gz_topic_name": "/clock",
                          "ros_type_name": "rosgraph_msgs/msg/Clock",
                          "gz_type_name": "gz.msgs.Clock", "direction": "GZ_TO_ROS"}
    assert entries[1]["gz_topic_name"] == "/world/default/imu"
    assert entries[1]["lazy"] is True


def test_bridge_rejects_bad_entries():
    with pytest.raises(ValueError):
        GzBridgeTopic("/a", "std_msgs/msg/String", "gz.msgs.StringMsg", "SIDEWAYS")
    clock_again = GzBridgeTopic("/clock", "rosgraph_msgs/msg/Clock", "gz.msgs.Clock", "GZ_TO_ROS")
    with pytest.raises(ValueError):
        generate_ros_gz_bridge_yaml([clock_again])


def test_ros_distro_pairing():
    assert gz_release_for_ros_distro("Jazzy") == "harmonic"
    assert gz_release_for_ros_distro("humble") == "fortress"
    assert gz_release_for_ros_distro("kilted") == "ionic"
    with pytest.raises(ValueError):
        gz_release_for_ros_distro("noetic")


@pytest.mark.parametrize("filename, name, severity", [
    ("gz-sim-physics-system", "gz::sim::systems::Physics", None),
    ("gz_ros2_control-system", "gz_ros2_control::GazeboSimROS2ControlPlugin", None),
    ("libgz_ros2_control-system.so", "gz_ros2_control::GazeboSimROS2ControlPlugin", None),
    ("libgz-sim8-physics-system.so", "gz::sim::systems::Physics", GZ_LINT_WARNING),
    ("gz-sim8-joint-state-publisher-system", "gz::sim::systems::JointStatePublisher", GZ_LINT_WARNING),
    ("ignition-gazebo6-physics-system", "ignition::gazebo::systems::Physics", GZ_LINT_WARNING),
    ("libign_ros2_control-system.so", "ign_ros2_control::IgnitionROS2ControlPlugin", GZ_LINT_WARNING),
    ("libgazebo_ros2_control.so", "gazebo_ros2_control", GZ_LINT_ERROR),
    ("libgz_ros2_control-system.so", "gz_ros2_control::GazeboSimSystem", GZ_LINT_ERROR),
    ("libgz-ros2-control-system.so", "gz_ros2_control::GazeboSimROS2ControlPlugin", GZ_LINT_ERROR),
])
def test_lint_gz_system_plugin(filename, name, severity):
    issues = lint_gz_system_plugin(filename, name)
    if severity is None:
        assert issues == []
    else:
        assert [issue.severity for issue in issues] == [severity]


@pytest.mark.parametrize("plugin, severity", [
    ("gz_ros2_control/GazeboSimSystem", None),
    ("mock_components/GenericSystem", None),
    ("${plugin}", None),
    ("ign_ros2_control/IgnitionSystem", GZ_LINT_WARNING),
    ("gazebo_ros2_control/GazeboSystem", GZ_LINT_ERROR),
    ("gz_ros2_control/GazeboSystem", GZ_LINT_ERROR),
])
def test_lint_hardware_plugin(plugin, severity):
    issues = lint_ros2_control_hardware_plugin(plugin)
    assert [issue.severity for issue in issues] == ([] if severity is None else [severity])


def _urdf(*elements):
    root = ET.Element("robot", name="r")
    ET.SubElement(root, "link", name="base_link")
    root.extend(elements)
    return ET.tostring(root, encoding="unicode")


def test_lint_gz_plugins_on_a_generated_urdf():
    ros2_control, gazebo = build_ros2_control_elements(["j1"], package_name="p")
    assert lint_gz_plugins(_urdf(ros2_control, gazebo)) == []


def test_lint_gz_plugins_flags_gz_hardware_without_system_plugin():
    ros2_control, _gazebo = build_ros2_control_elements(["j1"], package_name="p")
    issues = lint_gz_plugins(_urdf(ros2_control))
    assert [issue.severity for issue in issues] == [GZ_LINT_ERROR]


def test_lint_gz_plugins_ignores_mock_hardware():
    ros2_control, _gazebo = build_ros2_control_elements(
        ["j1"], package_name="p", hardware_plugin="mock_components/GenericSystem")
    assert lint_gz_plugins(_urdf(ros2_control)) == []


def test_xacro_conditional_wraps_the_gazebo_block():
    _ros2_control, gazebo = build_ros2_control_elements(["j1"], package_name="p")
    conditional = gz_ros2_control_xacro_conditional(gazebo)
    assert conditional.tag == "xacro:if"
    assert conditional.get("value") == "${plugin == 'gz_ros2_control/GazeboSimSystem'}"
    assert list(conditional) == [gazebo]
    with pytest.raises(ValueError):
        gz_ros2_control_xacro_conditional(gazebo, plugin_param="not a name")

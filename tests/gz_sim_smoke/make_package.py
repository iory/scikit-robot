"""Generate the ROS 2 package the gz sim smoke test builds and launches.

One package, two launch files, covering both ways a description reaches
the gz sim launch generator:

* ``launch/gazebo.launch.py`` -- written by :func:`build_moveit_package`
  (plain ``config/<robot>.urdf`` carrying the gz_ros2_control plugin),
  with the spawn height set by :func:`set_gazebo_spawn_height`.
* ``launch/gz_sim_xacro.launch.py`` -- a xacro whose ros2_control hardware
  is the ``plugin`` xacro argument and whose gz_ros2_control ``<gazebo>``
  block is kept only when that argument selects Gazebo, the shape a
  downstream exporter emits.

Usage: ``python make_package.py <package_dir>``
"""

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from skrobot.urdf.ros_config import build_moveit_package
from skrobot.urdf.ros_config import build_ros2_control_elements
from skrobot.urdf.ros_config import GZ_HARDWARE_PLUGIN
from skrobot.urdf.ros_config import gz_ros2_control_xacro_conditional
from skrobot.urdf.ros_config import lint_gz_plugins
from skrobot.urdf.ros_config import set_gazebo_spawn_height
from skrobot.urdf.ros_config import write_gz_sim_launch


PACKAGE_NAME = "gz_smoke"
ROBOT_NAME = "gz_smoke"
HERE = Path(__file__).resolve().parent
# A box base with a two-joint arm on it, mesh-free and with inertials
# everywhere (Gazebo drops a link without one).
URDF_PATH = HERE / "gz_smoke.urdf"
# Controller names build_moveit_package writes into ros2_controllers.yaml.
CONTROLLERS = ("joint_state_broadcaster", "all_joints_controller")
CONTROL_XACRO = "urdf/{}_control.urdf.xacro".format(ROBOT_NAME)


def write_control_xacro(package_dir, urdf_text):
    """Write the xacro variant: the robot fixed to ``world``, its
    ros2_control hardware a ``plugin`` xacro argument."""
    source = ET.fromstring(urdf_text)
    joints = [joint.get("name") for joint in source.findall("joint")
              if joint.get("type") != "fixed" and joint.find("mimic") is None]
    ros2_control, gazebo = build_ros2_control_elements(
        joints, package_name=PACKAGE_NAME,
        controllers_file="ros2_controllers.yaml",
        hardware_plugin="$(arg plugin)")

    root = ET.Element("robot", attrib={"name": ROBOT_NAME,
                                       "xmlns:xacro": "http://ros.org/wiki/xacro"})
    ET.SubElement(root, "xacro:arg", attrib={
        "name": "plugin", "default": "mock_components/GenericSystem"})
    ET.SubElement(root, "xacro:property", attrib={
        "name": "plugin", "value": "$(arg plugin)"})
    ET.SubElement(root, "link", attrib={"name": "world"})
    anchor = ET.SubElement(root, "joint", attrib={"name": "world_joint", "type": "fixed"})
    ET.SubElement(anchor, "parent", attrib={"link": "world"})
    ET.SubElement(anchor, "child", attrib={"link": source.find("link").get("name")})
    root.extend(list(source))
    root.append(ros2_control)
    root.append(gz_ros2_control_xacro_conditional(gazebo))
    ET.indent(root, space="  ")
    path = package_dir / CONTROL_XACRO
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    package_dir = parser.parse_args().package_dir

    urdf_text = URDF_PATH.read_text(encoding="utf-8")
    build_moveit_package(package_dir, urdf_text, ROBOT_NAME, package_name=PACKAGE_NAME)
    config_urdf = package_dir / "config" / "{}.urdf".format(ROBOT_NAME)
    if not config_urdf.exists():
        sys.exit("build_moveit_package wrote no {}".format(config_urdf))
    issues = lint_gz_plugins(config_urdf.read_text(encoding="utf-8"))
    if issues:
        sys.exit("gz plugin lint failed: {}".format(issues))
    spawn_z = set_gazebo_spawn_height(package_dir, ROBOT_NAME, package_name=PACKAGE_NAME)
    print("gazebo.launch.py spawn height: {} m".format(spawn_z))

    write_control_xacro(package_dir, urdf_text)
    write_gz_sim_launch(
        package_dir / "launch" / "gz_sim_xacro.launch.py",
        package_name=PACKAGE_NAME,
        robot_name=ROBOT_NAME,
        description_file=CONTROL_XACRO,
        xacro_args={"plugin": GZ_HARDWARE_PLUGIN},
        controllers=CONTROLLERS,
    )
    print("generated {}".format(package_dir))


if __name__ == "__main__":
    main()

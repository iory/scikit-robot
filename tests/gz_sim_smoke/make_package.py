"""Generate the ROS 2 package the gz sim smoke test builds and launches.

One package, two launch files, covering both ways a description reaches
the gz sim launch generator:

* ``launch/gazebo.launch.py`` -- written by :func:`build_moveit_package`
  (plain ``config/<robot>.urdf`` carrying the gz_ros2_control plugin),
  with the spawn height set by :func:`set_gazebo_spawn_height`.
* ``launch/gz_sim_xacro.launch.py`` -- a xacro whose ros2_control hardware
  is the ``plugin`` xacro argument and whose gz_ros2_control ``<gazebo>``
  block is kept only when that argument selects Gazebo, the shape a
  downstream exporter emits.  It also carries an IMU on a frame link of
  the forearm and a contact sensor on the forearm, bridged to ROS.

It also writes ``collision_names/``: URDFs and the collision names
:func:`gz_collision_names` expects Gazebo to give them, for run.sh to
compare with ``gz sdf -p``.

Usage: ``python make_package.py <package_dir>``
"""

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from skrobot.urdf.ros_config import build_moveit_package
from skrobot.urdf.ros_config import build_gz_sensor_elements
from skrobot.urdf.ros_config import build_ros2_control_elements
from skrobot.urdf.ros_config import generate_ros_gz_bridge_yaml
from skrobot.urdf.ros_config import GZ_HARDWARE_PLUGIN
from skrobot.urdf.ros_config import gz_collision_names
from skrobot.urdf.ros_config import gz_lumped_link
from skrobot.urdf.ros_config import gz_ros2_control_xacro_conditional
from skrobot.urdf.ros_config import gz_sensor_bridge_topics
from skrobot.urdf.ros_config import GzSensor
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
SENSOR_BRIDGE = "config/ros_gz_bridge_sensors.yaml"
# The IMU sits on a frame link (a fixed child with no geometry) of the
# forearm, so Gazebo lumps it into the forearm with its pose.
IMU_FRAME = "forearm_imu_frame"
SENSORS = (GzSensor("forearm_imu", "imu", IMU_FRAME),
           GzSensor("forearm_contact", "contact", "forearm"))

_INERTIAL = ('<inertial><mass value="1"/>'
             '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>')
_BOX = '<geometry><box size="0.1 0.1 0.1"/></geometry>'


def _names_case():
    """A URDF exercising every collision-renaming rule: named and unnamed
    collisions, fixed links lumped depth first in joint-name order, a
    preserved fixed joint, a moving joint and the world link."""
    def link(name, *collisions):
        body = "".join("<collision>{}</collision>".format(_BOX) if c is None else
                       '<collision name="{}">{}</collision>'.format(c, _BOX)
                       for c in collisions)
        return '<link name="{}">{}{}</link>'.format(name, body, _INERTIAL)

    def joint(name, parent, child, kind="fixed"):
        limit = ('<limit lower="-1" upper="1" effort="1" velocity="1"/>'
                 if kind == "revolute" else "")
        return ('<joint name="{}" type="{}"><parent link="{}"/><child link="{}"/>{}</joint>'
                .format(name, kind, parent, child, limit))

    return "".join([
        '<robot name="names">', link("world"),
        link("base", None, "shell", None), link("z_plate", None), link("bracket", "pad"),
        link("cap", None, None), link("arm", None), link("hand", "palm", None),
        link("kept", None),
        joint("anchor", "world", "base"),
        joint("zz_plate", "base", "z_plate"), joint("aa_bracket", "base", "bracket"),
        joint("bracket_cap", "bracket", "cap"),
        joint("shoulder", "base", "arm", "revolute"), joint("wrist", "arm", "hand"),
        joint("keep", "arm", "kept"),
        '<gazebo reference="keep"><preserveFixedJoint>true</preserveFixedJoint></gazebo>',
        "</robot>"])


def write_collision_name_cases(out_dir):
    """Write URDFs and the Gazebo collision names expected per merged link."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = {"names.urdf": _names_case(),
             "gz_smoke.urdf": URDF_PATH.read_text(encoding="utf-8")}
    expected = {}
    for filename, urdf in cases.items():
        (out_dir / filename).write_text(urdf, encoding="utf-8")
        root = ET.fromstring(urdf)
        merged = {}
        for el in root.findall("link"):
            name = el.get("name")
            names = gz_collision_names(root, name)
            if names:
                merged.setdefault(gz_lumped_link(root, name), []).extend(names)
        expected[filename] = {k: sorted(v) for k, v in merged.items()}
    (out_dir / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")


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
    ET.SubElement(root, "link", attrib={"name": IMU_FRAME})
    imu_joint = ET.SubElement(root, "joint", attrib={"name": IMU_FRAME + "_joint",
                                                     "type": "fixed"})
    ET.SubElement(imu_joint, "parent", attrib={"link": "forearm"})
    ET.SubElement(imu_joint, "child", attrib={"link": IMU_FRAME})
    ET.SubElement(imu_joint, "origin", attrib={"xyz": "0 0 0.2"})
    root.extend(build_gz_sensor_elements(root, SENSORS))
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
    (package_dir / SENSOR_BRIDGE).write_text(
        generate_ros_gz_bridge_yaml(gz_sensor_bridge_topics(SENSORS)), encoding="utf-8")
    write_collision_name_cases(package_dir / "collision_names")
    write_gz_sim_launch(
        package_dir / "launch" / "gz_sim_xacro.launch.py",
        package_name=PACKAGE_NAME,
        robot_name=ROBOT_NAME,
        description_file=CONTROL_XACRO,
        xacro_args={"plugin": GZ_HARDWARE_PLUGIN},
        controllers=CONTROLLERS,
        bridge_config=SENSOR_BRIDGE,
    )
    print("generated {}".format(package_dir))


if __name__ == "__main__":
    main()

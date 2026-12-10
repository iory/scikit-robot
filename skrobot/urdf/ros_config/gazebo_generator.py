"""
Gazebo configuration file generators.

Generates world and plugin configuration files, the ros2_control
elements gz_ros2_control needs, the ros_gz_bridge config, and checks
plugin names against what the paired Gazebo release actually loads.
"""


from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
from typing import Iterable
from typing import Sequence
import xml.etree.ElementTree as ET

import yaml


# gz_ros2_control, the ros2_control integration for Gazebo (formerly
# "Ignition").  Gazebo Classic and its gazebo_ros2_control plugin reached
# end of life in January 2025 and are not supported here.
# Names as registered by gz_ros2_control's gz_hardware_plugins.xml
# (https://github.com/ros-controls/gz_ros2_control/blob/jazzy/gz_ros2_control/gz_hardware_plugins.xml).
GZ_HARDWARE_PLUGIN = "gz_ros2_control/GazeboSimSystem"
GZ_SYSTEM_PLUGIN_FILENAME = "libgz_ros2_control-system.so"
GZ_SYSTEM_PLUGIN_NAME = "gz_ros2_control::GazeboSimROS2ControlPlugin"

# Recommended ROS 2 / Gazebo pairings, from the table at
# https://gazebosim.org/docs/all/ros_installation/ .  Only the pairings
# that ship binary ros_gz packages are listed; anything else is a source
# build this module makes no promises about.
ROS_DISTRO_GZ_RELEASES = {
    "humble": "fortress",
    "jazzy": "harmonic",
    "kilted": "ionic",
}

# ros_gz_bridge YAML ``direction`` values, see
# https://docs.ros.org/en/jazzy/p/ros_gz_bridge/__README.html
GZ_BRIDGE_DIRECTIONS = ("BIDIRECTIONAL", "GZ_TO_ROS", "ROS_TO_GZ")

# Severity levels of a :class:`GzPluginIssue`.
GZ_LINT_ERROR = "error"
GZ_LINT_WARNING = "warning"


def gz_release_for_ros_distro(ros_distro: str) -> str:
    """
    Gazebo release paired with a ROS 2 distribution.

    Parameters
    ----------
    ros_distro : str
        ROS 2 distribution name, e.g. ``'jazzy'`` (case-insensitive).

    Returns
    -------
    str
        Gazebo release name, e.g. ``'harmonic'``.

    Raises
    ------
    ValueError
        For a distribution with no binary ROS / Gazebo pairing listed in
        :data:`ROS_DISTRO_GZ_RELEASES`.
    """
    key = ros_distro.strip().lower()
    if key not in ROS_DISTRO_GZ_RELEASES:
        raise ValueError(
            "no Gazebo release is paired with ROS 2 '{}'; known: {}".format(
                ros_distro, ", ".join(sorted(ROS_DISTRO_GZ_RELEASES))))
    return ROS_DISTRO_GZ_RELEASES[key]


@dataclass(frozen=True)
class GzBridgeTopic:
    """
    One ros_gz_bridge entry.

    Parameters
    ----------
    ros_topic_name : str
        Topic name on the ROS side.
    ros_type_name : str
        ROS message type, e.g. ``'sensor_msgs/msg/Imu'``.
    gz_type_name : str
        Gazebo message type, e.g. ``'gz.msgs.IMU'``.
    direction : str
        One of :data:`GZ_BRIDGE_DIRECTIONS`.
    gz_topic_name : str, optional
        Topic name on the Gazebo side; the ROS name when omitted.
    lazy : bool, optional
        Only bridge while the output side has a subscriber.  Left out of
        the YAML (the bridge's default) when omitted.
    """

    ros_topic_name: str
    ros_type_name: str
    gz_type_name: str
    direction: str
    gz_topic_name: str | None = None
    lazy: bool | None = None

    def __post_init__(self):
        if self.direction not in GZ_BRIDGE_DIRECTIONS:
            raise ValueError("bridge direction must be one of {}, not {!r}".format(
                GZ_BRIDGE_DIRECTIONS, self.direction))
        for field in ("ros_topic_name", "ros_type_name", "gz_type_name"):
            if not getattr(self, field):
                raise ValueError("bridge entry needs a non-empty {}".format(field))

    def to_dict(self) -> dict[str, Any]:
        """
        Entry as ros_gz_bridge reads it from its ``config_file``.

        Returns
        -------
        dict
            Keys in the order the ros_gz_bridge README lists them.
        """
        entry = {
            "ros_topic_name": self.ros_topic_name,
            "gz_topic_name": self.gz_topic_name or self.ros_topic_name,
            "ros_type_name": self.ros_type_name,
            "gz_type_name": self.gz_type_name,
            "direction": self.direction,
        }
        if self.lazy is not None:
            entry["lazy"] = self.lazy
        return entry


# Gazebo publishes simulation time; every node runs with use_sim_time, so
# without this one-way bridge nothing on the ROS side ever sees time advance.
CLOCK_BRIDGE_TOPIC = GzBridgeTopic(
    ros_topic_name="/clock",
    ros_type_name="rosgraph_msgs/msg/Clock",
    gz_type_name="gz.msgs.Clock",
    direction="GZ_TO_ROS",
)


def generate_ros_gz_bridge_yaml(topics: Iterable[GzBridgeTopic] = ()) -> str:
    """
    Generate a ros_gz_bridge ``config_file``.

    ``/clock`` is always bridged first; ``topics`` (e.g. sensor topics)
    follow in the order given.

    Parameters
    ----------
    topics : iterable of GzBridgeTopic
        Extra entries.  An entry for ``/clock`` itself is rejected, as
        is the same ROS topic twice.

    Returns
    -------
    str
        YAML text: a list of bridge entries.

    Raises
    ------
    ValueError
        On a duplicate ROS topic name.
    """
    entries = [CLOCK_BRIDGE_TOPIC, *topics]
    seen = set()
    for entry in entries:
        if entry.ros_topic_name in seen:
            raise ValueError("ROS topic {!r} is bridged twice".format(entry.ros_topic_name))
        seen.add(entry.ros_topic_name)
    header = "# ros_gz_bridge config generated by scikit-robot\n"
    return header + yaml.safe_dump([entry.to_dict() for entry in entries],
                                   sort_keys=False, default_flow_style=False)


@dataclass(frozen=True)
class GzPluginIssue:
    """
    A plugin name the target Gazebo release will not load as intended.

    Parameters
    ----------
    severity : str
        :data:`GZ_LINT_ERROR` (will not load) or :data:`GZ_LINT_WARNING`
        (loads, but only on some releases or through a deprecated alias).
    value : str
        The offending filename, class name or hardware plugin.
    message : str
        What is wrong and what to write instead.
    """

    severity: str
    value: str
    message: str


# libgz-sim8-physics-system.so / gz-sim8-physics-system: the major version
# baked in.  Since Harmonic the version-less gz-sim-<name>-system form is
# the documented one (https://gazebosim.org/docs/harmonic/migrating_gazebo_classic_ros2_packages/,
# https://gazebosim.org/docs/all/release_notes/), and it keeps working when
# the ROS distro moves to the next Gazebo release.
_VERSIONED_GZ_SIM = re.compile(r"^(?:lib)?gz-sim(\d+)-(.+?)(?:\.so(?:\.[\d.]+)?)?$")
# The Fortress-era "Ignition" names, e.g. ignition-gazebo6-physics-system.
_IGNITION_GAZEBO = re.compile(r"^(?:lib)?ignition-gazebo\d*-(.+?)(?:\.so(?:\.[\d.]+)?)?$")
_GZ_ROS2_CONTROL_FILENAMES = {"gz_ros2_control-system", "libgz_ros2_control-system.so"}
# Old names gz_ros2_control still registers only "for backward compatibility
# with old ign* plugin names" (its gz_hardware_plugins.xml).
_IGN_ROS2_CONTROL_FILENAMES = {"ign_ros2_control-system", "libign_ros2_control-system.so"}
_IGN_HARDWARE_PLUGIN = "ign_ros2_control/IgnitionSystem"
_IGN_SYSTEM_PLUGIN_NAME = "ign_ros2_control::IgnitionROS2ControlPlugin"
# Gazebo Classic's integration, which has no Harmonic build at all.
_CLASSIC_ROS2_CONTROL = re.compile(r"gazebo_ros2_control")


def lint_gz_system_plugin(filename: str, name: str) -> list[GzPluginIssue]:
    """
    Check one ``<plugin filename=... name=...>`` of a ``<gazebo>`` block.

    Parameters
    ----------
    filename : str
        The plugin's ``filename`` attribute.
    name : str
        The plugin's ``name`` attribute (its class).

    Returns
    -------
    list of GzPluginIssue
        Empty when nothing is wrong.
    """
    issues = []
    versioned = _VERSIONED_GZ_SIM.match(filename)
    if versioned:
        issues.append(GzPluginIssue(
            GZ_LINT_WARNING, filename,
            "versioned Gazebo plugin filename (gz-sim{}): write 'gz-sim-{}' so it "
            "loads on every Gazebo release, not only this one".format(
                versioned.group(1), versioned.group(2))))
    ignition = _IGNITION_GAZEBO.match(filename)
    if ignition:
        issues.append(GzPluginIssue(
            GZ_LINT_WARNING, filename,
            "Ignition-era plugin filename: write 'gz-sim-{}' for Harmonic and "
            "later".format(ignition.group(1))))

    if _CLASSIC_ROS2_CONTROL.search(filename) or _CLASSIC_ROS2_CONTROL.search(name):
        issues.append(GzPluginIssue(
            GZ_LINT_ERROR, filename,
            "gazebo_ros2_control is the Gazebo Classic plugin; use filename "
            "'{}' and name '{}'".format(GZ_SYSTEM_PLUGIN_FILENAME, GZ_SYSTEM_PLUGIN_NAME)))
    elif filename in _IGN_ROS2_CONTROL_FILENAMES or name == _IGN_SYSTEM_PLUGIN_NAME:
        issues.append(GzPluginIssue(
            GZ_LINT_WARNING, filename if filename in _IGN_ROS2_CONTROL_FILENAMES else name,
            "ign_ros2_control is a backward-compatibility alias; use filename "
            "'{}' and name '{}'".format(GZ_SYSTEM_PLUGIN_FILENAME, GZ_SYSTEM_PLUGIN_NAME)))
    elif filename in _GZ_ROS2_CONTROL_FILENAMES and name != GZ_SYSTEM_PLUGIN_NAME:
        issues.append(GzPluginIssue(
            GZ_LINT_ERROR, name,
            "gz_ros2_control's system plugin class is '{}', not {!r}".format(
                GZ_SYSTEM_PLUGIN_NAME, name)))
    elif name == GZ_SYSTEM_PLUGIN_NAME and filename not in _GZ_ROS2_CONTROL_FILENAMES:
        issues.append(GzPluginIssue(
            GZ_LINT_ERROR, filename,
            "class '{}' lives in '{}', not {!r}".format(
                GZ_SYSTEM_PLUGIN_NAME, GZ_SYSTEM_PLUGIN_FILENAME, filename)))
    return issues


def lint_ros2_control_hardware_plugin(plugin: str) -> list[GzPluginIssue]:
    """
    Check a ``<ros2_control><hardware><plugin>`` value meant for Gazebo.

    Values that are not a Gazebo hardware interface (``mock_components/
    GenericSystem``, a real robot's driver, a xacro ``${plugin}``
    expression) are not this check's business and pass.

    Parameters
    ----------
    plugin : str
        The hardware plugin name.

    Returns
    -------
    list of GzPluginIssue
        Empty when nothing is wrong.
    """
    plugin = plugin.strip()
    if plugin == _IGN_HARDWARE_PLUGIN:
        return [GzPluginIssue(
            GZ_LINT_WARNING, plugin,
            "'{}' is a backward-compatibility alias; use '{}'".format(
                plugin, GZ_HARDWARE_PLUGIN))]
    if _CLASSIC_ROS2_CONTROL.search(plugin):
        return [GzPluginIssue(
            GZ_LINT_ERROR, plugin,
            "'{}' is the Gazebo Classic hardware interface; use '{}'".format(
                plugin, GZ_HARDWARE_PLUGIN))]
    if plugin.startswith("gz_ros2_control/") and plugin != GZ_HARDWARE_PLUGIN:
        return [GzPluginIssue(
            GZ_LINT_ERROR, plugin,
            "gz_ros2_control registers '{}', not '{}'".format(GZ_HARDWARE_PLUGIN, plugin))]
    return []


def lint_gz_plugins(urdf: str | ET.Element) -> list[GzPluginIssue]:
    """
    Check every Gazebo plugin and ros2_control hardware plugin in a URDF.

    Besides the per-name checks of :func:`lint_gz_system_plugin` and
    :func:`lint_ros2_control_hardware_plugin`, a ros2_control block on
    gz_ros2_control's hardware interface with no gz_ros2_control system
    plugin in any ``<gazebo>`` block is an error: nothing would load the
    controller manager, so the robot spawns limp.  The sensors are checked
    too (:func:`~skrobot.urdf.ros_config.gazebo_sensors.lint_gz_sensors`).

    Parameters
    ----------
    urdf : str or xml.etree.ElementTree.Element
        URDF XML text or its root element.  Run xacro first: an unexpanded
        ``<xacro:if>`` hides the plugins inside it from this check.

    Returns
    -------
    list of GzPluginIssue
        Empty when nothing is wrong.
    """
    root = ET.fromstring(urdf) if isinstance(urdf, str) else urdf
    issues = []
    has_gz_system = False
    for plugin in root.iter("plugin"):
        filename = plugin.get("filename")
        if filename is None:
            continue
        name = plugin.get("name", "")
        issues.extend(lint_gz_system_plugin(filename, name))
        if name in (GZ_SYSTEM_PLUGIN_NAME, _IGN_SYSTEM_PLUGIN_NAME):
            has_gz_system = True
    uses_gz_hardware = False
    for hardware_plugin in root.findall("ros2_control/hardware/plugin"):
        value = (hardware_plugin.text or "").strip()
        issues.extend(lint_ros2_control_hardware_plugin(value))
        if value in (GZ_HARDWARE_PLUGIN, _IGN_HARDWARE_PLUGIN):
            uses_gz_hardware = True
    if uses_gz_hardware and not has_gz_system:
        issues.append(GzPluginIssue(
            GZ_LINT_ERROR, GZ_HARDWARE_PLUGIN,
            "ros2_control uses '{}' but no <gazebo> block loads the '{}' system "
            "plugin, so no controller manager starts".format(
                GZ_HARDWARE_PLUGIN, GZ_SYSTEM_PLUGIN_NAME)))
    from skrobot.urdf.ros_config.gazebo_sensors import lint_gz_sensors
    issues.extend(lint_gz_sensors(root))
    return issues


def generate_gazebo_config(
    physics: dict[str, Any],
    plugins: list[dict[str, Any]],
) -> str:
    """
    Generate Gazebo world configuration snippet.

    Parameters
    ----------
    physics : dict
        Physics configuration with:
        - solver: Physics engine (ode, bullet, simbody, dart)
        - step_size: Simulation step size in seconds
        - real_time_factor: Real-time factor
    plugins : list
        List of plugin configurations with:
        - name: Plugin name
        - filename: Plugin library filename
        - enabled: Whether plugin is enabled
        - parameters: Dict of plugin parameters

    Returns
    -------
    str
        Gazebo SDF/world configuration snippet.
    """
    solver = physics.get("solver", "ode")
    step_size = physics.get("step_size", 0.001)
    rtf = physics.get("real_time_factor", 1.0)

    lines = [
        "<!-- Gazebo Configuration Generated by scikit-robot -->",
        "",
        f'<physics name="default_physics" type="{solver}">',
        f"  <max_step_size>{step_size}</max_step_size>",
        f"  <real_time_factor>{rtf}</real_time_factor>",
        f"  <real_time_update_rate>{int(1 / step_size)}</real_time_update_rate>",
        "</physics>",
        "",
    ]

    # Plugins
    for plugin in plugins:
        if not plugin.get("enabled", True):
            continue

        name = plugin["name"]
        filename = plugin["filename"]
        params = plugin.get("parameters", {})

        lines.append(f'<plugin filename="{filename}" name="{name}">')
        for key, value in params.items():
            lines.append(f"  <{key}>{value}</{key}>")
        lines.append("</plugin>")
        lines.append("")

    return "\n".join(lines)


def build_ros2_control_elements(
    joint_names: Iterable[str],
    package_name: str,
    controllers_file: str = "controllers.yaml",
    name: str = "GazeboSimSystem",
    command_interfaces: Sequence[str] = ("position",),
    state_interfaces: Sequence[str] = ("position", "velocity"),
    hardware_plugin: str = GZ_HARDWARE_PLUGIN,
    joint_limits: dict[str, tuple[float, float]] | None = None,
) -> tuple[ET.Element, ET.Element]:
    """
    Build the ``<ros2_control>`` and ``<gazebo>`` elements for gz_ros2_control.

    Callers either serialize these into a standalone xacro snippet (see
    :func:`generate_ros2_control_xacro`) or append them to a URDF tree.
    With another ``hardware_plugin`` (``mock_components/GenericSystem``, or
    a real robot's driver) the ``<ros2_control>`` element stands on its own
    and the ``<gazebo>`` one is simply not used.

    Parameters
    ----------
    joint_names : iterable of str
        Joints to expose. Fixed and mimic joints must already be filtered
        out: a mimic joint is constrained by the URDF ``<mimic>`` tag,
        which gz_ros2_control enforces itself, so commanding it too would
        fight that constraint.
    package_name : str
        ROS package the plugin loads its controller config from
        (``$(find <package_name>)/config/<controllers_file>``).
    controllers_file : str
        Controller config filename inside that package's ``config/``.
    name : str
        Name attribute of the ``<ros2_control>`` element.
    command_interfaces : sequence of str
        Command interfaces to declare per joint.
    state_interfaces : sequence of str
        State interfaces to declare per joint.
    hardware_plugin : str
        ros2_control hardware interface: gz_ros2_control by default,
        ``mock_components/GenericSystem`` to run controllers with no
        simulator or robot, or a real robot's driver.
    joint_limits : dict of str to (float, float), optional
        ``(lower, upper)`` per joint name. A listed joint's position command
        interface gets them as ``min``/``max``, and its position state
        interface an ``initial_value`` of 0 clamped into them -- the pose a
        mock or simulated joint starts in, which must be a reachable one.

    Returns
    -------
    tuple of xml.etree.ElementTree.Element
        The ``<ros2_control>`` and ``<gazebo>`` elements.
    """
    joint_limits = joint_limits or {}
    ros2_control = ET.Element("ros2_control", attrib={"name": name,
                                                      "type": "system"})
    hardware = ET.SubElement(ros2_control, "hardware")
    ET.SubElement(hardware, "plugin").text = hardware_plugin

    def param(parent, key, value):
        ET.SubElement(parent, "param", attrib={"name": key}).text = \
            "{:.10g}".format(value)

    for joint_name in joint_names:
        joint_el = ET.SubElement(ros2_control, "joint",
                                 attrib={"name": joint_name})
        limits = joint_limits.get(joint_name)
        for interface in command_interfaces:
            el = ET.SubElement(joint_el, "command_interface",
                               attrib={"name": interface})
            if limits is not None and interface == "position":
                param(el, "min", limits[0])
                param(el, "max", limits[1])
        for interface in state_interfaces:
            el = ET.SubElement(joint_el, "state_interface",
                               attrib={"name": interface})
            if limits is not None and interface == "position":
                param(el, "initial_value", min(max(0.0, limits[0]), limits[1]))

    gazebo = ET.Element("gazebo")
    plugin = ET.SubElement(gazebo, "plugin",
                           attrib={"filename": GZ_SYSTEM_PLUGIN_FILENAME,
                                   "name": GZ_SYSTEM_PLUGIN_NAME})
    ET.SubElement(plugin, "parameters").text = (
        "$(find {})/config/{}".format(package_name, controllers_file))
    return ros2_control, gazebo


def gz_ros2_control_xacro_conditional(
    gazebo: ET.Element,
    plugin_param: str = "plugin",
) -> ET.Element:
    """
    Wrap a ``<gazebo>`` element so xacro keeps it only for gz_ros2_control.

    For a xacro whose ros2_control hardware is a parameter (``plugin:=
    mock_components/GenericSystem`` by default, ``plugin:=gz_ros2_control/
    GazeboSimSystem`` in simulation), the gz_ros2_control system plugin
    must be present exactly when that parameter selects it: without it
    Gazebo starts no controller manager, and with it a mock or real robot
    would carry a dangling Gazebo plugin.

    Parameters
    ----------
    gazebo : xml.etree.ElementTree.Element
        The ``<gazebo>`` element from :func:`build_ros2_control_elements`.
    plugin_param : str
        Name of the xacro property (macro parameter or ``$(arg)``-backed
        property) holding the hardware plugin.

    Returns
    -------
    xml.etree.ElementTree.Element
        ``<xacro:if value="${<plugin_param> == '...GazeboSimSystem'}">``
        holding ``gazebo``.  Its document must declare the ``xacro``
        namespace, as any xacro file does.
    """
    if not re.match(r"^[A-Za-z_]\w*$", plugin_param):
        raise ValueError("{!r} is not a xacro property name".format(plugin_param))
    conditional = ET.Element("xacro:if", attrib={
        "value": "${{{} == '{}'}}".format(plugin_param, GZ_HARDWARE_PLUGIN)})
    conditional.append(gazebo)
    return conditional


def generate_ros2_control_xacro(
    joints: list[dict[str, Any]],
    package_name: str = "robot_config",
    controllers_file: str = "controllers.yaml",
    hardware_plugin: str = GZ_HARDWARE_PLUGIN,
) -> str:
    """
    Generate a ros2_control URDF/Xacro snippet for Gazebo.

    Parameters
    ----------
    joints : list
        List of joint configurations with:
        - name: Joint name
        - type: Joint type (revolute, prismatic, etc.)
        - is_mimic: Whether the joint is passively driven by another
        - lower_limit, upper_limit: Its range, written as the position
          interface's ``min``/``max`` (not for a continuous joint)
    package_name : str
        ROS package the plugin loads its controller config from
        (``$(find <package_name>)``).  Pass the exported package's name.
    controllers_file : str
        Controller config filename inside that package's ``config/``.
    hardware_plugin : str
        ros2_control hardware interface (see
        :func:`build_ros2_control_elements`).

    Returns
    -------
    str
        ros2_control Xacro file.  The ``<ros2_control>`` and ``<gazebo>``
        elements are wrapped in a ``<robot>`` root with the xacro namespace,
        so the file is a well-formed XML document that another description
        can pull in with ``<xacro:include>`` (xacro drops the root of an
        included file and keeps its children).
    """
    driven = [joint for joint in joints
              if joint.get("type") != "fixed" and not joint.get("is_mimic")]
    ros2_control, gazebo = build_ros2_control_elements(
        [joint["name"] for joint in driven],
        package_name=package_name,
        controllers_file=controllers_file,
        command_interfaces=("position", "velocity"),
        state_interfaces=("position", "velocity", "effort"),
        hardware_plugin=hardware_plugin,
        joint_limits={joint["name"]: (joint["lower_limit"],
                                      joint["upper_limit"])
                      for joint in driven
                      if joint.get("type") in ("revolute", "prismatic")
                      # a joint with no <limit> parses as 0..0: writing that
                      # would lock it, so only a real range is passed on
                      and joint.get("lower_limit", 0.0)
                      < joint.get("upper_limit", 0.0)})

    for element in (ros2_control, gazebo):
        if hasattr(ET, "indent"):
            ET.indent(element, space="  ", level=1)

    return "\n".join([
        '<?xml version="1.0"?>',
        "<!-- ros2_control Configuration for Gazebo -->",
        "<!-- Generated by scikit-robot -->",
        '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">',
        "  " + ET.tostring(ros2_control, encoding="unicode"),
        "",
        "  " + ET.tostring(gazebo, encoding="unicode"),
        "</robot>",
        "",
    ])

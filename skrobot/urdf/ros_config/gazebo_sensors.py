"""
Gazebo (gz sim) sensors declared in a URDF.

A sensor goes in a ``<gazebo reference="<link>">`` block, and three things
decide whether it ever reaches ROS:

* **Gazebo has to run the sensor's system.**  The ``empty.sdf`` world
  shipped with Gazebo Harmonic loads the contact system but not the IMU
  one, and an IMU without it publishes nothing and reports no error.  So
  :func:`build_gz_sensor_elements` also returns a ``<gazebo>`` block that
  loads every system its sensors need, from the model itself.
* **A contact sensor names collisions as Gazebo renamed them.**  When the
  URDF is converted to SDFormat every collision is renamed, and links on
  fixed joints are merged ("lumped") into their parent along with their
  collisions and sensors.  :func:`gz_collision_names` reproduces that
  renaming, so a contact sensor can be written against the URDF link.
* **The topic has to be bridged.**  :func:`gz_sensor_bridge_topics` gives
  the ros_gz_bridge entries for
  :func:`~skrobot.urdf.ros_config.gazebo_generator.generate_ros_gz_bridge_yaml`.

A sensor sits at its link's frame: put a frame link (a fixed child with no
geometry) where the sensor should be, and the messages carry that link's
name as their ``frame_id``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Iterable
import xml.etree.ElementTree as ET

from skrobot.urdf.ros_config.gazebo_generator import GzBridgeTopic


# Per sensor type: the system that runs it and the message types its topic
# carries, ROS side and Gazebo side (ros_gz_bridge's mapping table,
# https://github.com/gazebosim/ros_gz/tree/jazzy/ros_gz_bridge#readme).
GZ_SENSOR_TYPES = {
    "imu": {
        "system_filename": "gz-sim-imu-system",
        "system_name": "gz::sim::systems::Imu",
        "ros_type_name": "sensor_msgs/msg/Imu",
        "gz_type_name": "gz.msgs.IMU",
    },
    "contact": {
        "system_filename": "gz-sim-contact-system",
        "system_name": "gz::sim::systems::Contact",
        "ros_type_name": "ros_gz_interfaces/msg/Contacts",
        "gz_type_name": "gz.msgs.Contacts",
    },
}

# A URDF link with this name is Gazebo's world, not a part of the model: a
# fixed joint to it bolts the model down instead of being lumped.
_WORLD_LINK = "world"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class GzSensor:
    """
    One Gazebo sensor on a URDF link.

    Parameters
    ----------
    name : str
        Sensor name, unique within the robot (letters, digits and ``_``).
    type : str
        A key of :data:`GZ_SENSOR_TYPES`: ``'imu'`` or ``'contact'``.
    link : str
        URDF link the sensor is on.  An IMU measures at that link's frame
        and reports it as ``frame_id``; a contact sensor reports the
        contacts of that link's collisions.
    topic : str, optional
        Topic on both the Gazebo and the ROS side; ``'/<name>'`` when
        omitted.
    update_rate : float
        Hz.
    """

    name: str
    type: str
    link: str
    topic: str | None = None
    update_rate: float = 100.0

    def __post_init__(self):
        if not _NAME.match(self.name):
            raise ValueError(
                "sensor name {!r} must be letters, digits and '_'".format(self.name))
        if self.type not in GZ_SENSOR_TYPES:
            raise ValueError("sensor {!r}: type must be one of {}, not {!r}".format(
                self.name, sorted(GZ_SENSOR_TYPES), self.type))
        if not self.link:
            raise ValueError("sensor {!r} needs a link".format(self.name))
        if not self.update_rate > 0:
            raise ValueError("sensor {!r}: update_rate must be positive".format(self.name))

    @property
    def resolved_topic(self) -> str:
        """Topic the sensor publishes on, Gazebo and ROS side alike."""
        topic = self.topic or self.name
        return topic if topic.startswith("/") else "/" + topic


def _parse(urdf):
    return ET.fromstring(urdf) if isinstance(urdf, str) else urdf


def _preserved_joints(root):
    """Fixed joints marked ``<preserveFixedJoint>``, which are not lumped."""
    preserved = set()
    for gazebo in root.findall("gazebo"):
        flag = gazebo.find("preserveFixedJoint")
        if gazebo.get("reference") and flag is not None \
                and (flag.text or "").strip().lower() in ("true", "1"):
            preserved.add(gazebo.get("reference"))
    return preserved


def gz_lumped_link(urdf: str | ET.Element, link: str) -> str:
    """
    Link that ``link`` ends up part of in Gazebo.

    SDFormat merges a link on a fixed joint into its parent, up the chain,
    unless the joint is marked ``<preserveFixedJoint>`` or its parent is
    the ``world`` link.

    Parameters
    ----------
    urdf : str or xml.etree.ElementTree.Element
        URDF text or its root element, xacro already expanded.
    link : str
        A link of the URDF.

    Returns
    -------
    str
        ``link`` itself, or the ancestor it is merged into.

    Raises
    ------
    ValueError
        For a link the URDF does not have.
    """
    root = _parse(urdf)
    if link not in {el.get("name") for el in root.findall("link")}:
        raise ValueError("the URDF has no link {!r}".format(link))
    preserved = _preserved_joints(root)
    parent_joint = {joint.find("child").get("link"): joint
                    for joint in root.findall("joint")}
    while link in parent_joint:
        joint = parent_joint[link]
        parent = joint.find("parent").get("link")
        if joint.get("type") != "fixed" or joint.get("name") in preserved \
                or parent == _WORLD_LINK:
            break
        link = parent
    return link


def gz_collision_names(urdf: str | ET.Element, link: str) -> list[str]:
    """
    Names Gazebo gives a URDF link's collisions.

    SDFormat's URDF conversion (checked against Gazebo Harmonic's
    ``gz sdf -p``) builds each merged link's collisions from the link's
    own, in document order, then those of every link lumped into it,
    depth first with sibling fixed joints in joint-name order.  The n-th
    collision of that list (counting from 0) is named

    * ``<target>_collision``, for an unnamed collision of the target link
      itself,
    * ``<target>_fixed_joint_lump__<base>_collision`` otherwise, ``<base>``
      being the URDF collision's ``name`` or, for an unnamed one, the
      link it came from,

    with ``_<n>`` appended for every n above 0.

    Parameters
    ----------
    urdf : str or xml.etree.ElementTree.Element
        URDF text or its root element, xacro already expanded.
    link : str
        A link of the URDF.

    Returns
    -------
    list of str
        Gazebo names of ``link``'s own collisions, in document order;
        empty for a link with none.  They belong to
        :func:`gz_lumped_link`\\ (``link``).
    """
    root = _parse(urdf)
    target = gz_lumped_link(root, link)
    links = {el.get("name"): el for el in root.findall("link")}
    preserved = _preserved_joints(root)
    lumped_children = defaultdict(list)
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        if joint.get("type") == "fixed" and joint.get("name") not in preserved \
                and parent != _WORLD_LINK:
            lumped_children[parent].append((joint.get("name"), joint.find("child").get("link")))

    order = []

    def visit(name):
        order.append(name)
        for _, child in sorted(lumped_children[name]):
            visit(child)

    visit(target)
    index = 0
    names = []
    for source in order:
        for collision in links[source].findall("collision"):
            given = collision.get("name")
            if given is None and source == target:
                base = "{}_collision".format(target)
            else:
                base = "{}_fixed_joint_lump__{}_collision".format(target, given or source)
            if source == link:
                names.append(base if index == 0 else "{}_{}".format(base, index))
            index += 1
    return names


def build_gz_sensor_elements(
    urdf: str | ET.Element,
    sensors: Iterable[GzSensor],
) -> list[ET.Element]:
    """
    Build the ``<gazebo>`` elements that add sensors to a URDF.

    Parameters
    ----------
    urdf : str or xml.etree.ElementTree.Element
        The URDF the elements go into, xacro already expanded (a contact
        sensor's collision names depend on it).
    sensors : iterable of GzSensor
        Sensors to add.

    Returns
    -------
    list of xml.etree.ElementTree.Element
        A ``<gazebo reference="<link>">`` block per sensor, then one
        ``<gazebo>`` block loading each system they need once.  Append
        them to the ``<robot>`` element.  Empty for no sensors.

    Raises
    ------
    ValueError
        On a sensor on a link the URDF does not have, a contact sensor on
        a link with no collision, or two sensors sharing a name or a
        topic.
    """
    root = _parse(urdf)
    sensors = list(sensors)
    for attr in ("name", "resolved_topic"):
        values = [getattr(sensor, attr) for sensor in sensors]
        duplicates = sorted({v for v in values if values.count(v) > 1})
        if duplicates:
            raise ValueError("sensor {} used twice: {}".format(attr.replace("resolved_", ""),
                                                               duplicates))
    elements = []
    for sensor in sensors:
        gz_lumped_link(root, sensor.link)  # raises for an unknown link
        gazebo = ET.Element("gazebo", attrib={"reference": sensor.link})
        el = ET.SubElement(gazebo, "sensor", attrib={"name": sensor.name, "type": sensor.type})
        ET.SubElement(el, "always_on").text = "true"
        ET.SubElement(el, "update_rate").text = "{:g}".format(sensor.update_rate)
        if sensor.type == "contact":
            collisions = gz_collision_names(root, sensor.link)
            if not collisions:
                raise ValueError("contact sensor {!r}: link {!r} has no collision".format(
                    sensor.name, sensor.link))
            contact = ET.SubElement(el, "contact")
            for name in collisions:
                ET.SubElement(contact, "collision").text = name
            # a contact sensor ignores <sensor><topic>; it reads this one
            ET.SubElement(contact, "topic").text = sensor.resolved_topic
        else:
            ET.SubElement(el, "topic").text = sensor.resolved_topic
            # without it the frame_id is Gazebo's scoped sensor name, which
            # no ROS frame matches
            ET.SubElement(el, "gz_frame_id").text = sensor.link
        elements.append(gazebo)
    systems = sorted({sensor.type for sensor in sensors})
    if systems:
        gazebo = ET.Element("gazebo")
        for sensor_type in systems:
            spec = GZ_SENSOR_TYPES[sensor_type]
            ET.SubElement(gazebo, "plugin", attrib={"filename": spec["system_filename"],
                                                    "name": spec["system_name"]})
        elements.append(gazebo)
    return elements


def gz_sensor_bridge_topics(sensors: Iterable[GzSensor]) -> list[GzBridgeTopic]:
    """
    ros_gz_bridge entries carrying sensors' messages from Gazebo to ROS.

    Parameters
    ----------
    sensors : iterable of GzSensor
        The sensors.

    Returns
    -------
    list of GzBridgeTopic
        One ``GZ_TO_ROS`` entry per sensor, same topic name on both
        sides, for
        :func:`~skrobot.urdf.ros_config.gazebo_generator.generate_ros_gz_bridge_yaml`.
    """
    return [GzBridgeTopic(ros_topic_name=sensor.resolved_topic,
                          ros_type_name=GZ_SENSOR_TYPES[sensor.type]["ros_type_name"],
                          gz_type_name=GZ_SENSOR_TYPES[sensor.type]["gz_type_name"],
                          direction="GZ_TO_ROS")
            for sensor in sensors]


def lint_gz_sensors(urdf: str | ET.Element) -> list:
    """
    Check the sensors in a URDF's ``<gazebo reference>`` blocks.

    Errors: a sensor on a link or joint the URDF does not have, and a
    contact sensor naming a collision Gazebo will not have (see
    :func:`gz_collision_names`), which reports nothing.  Warnings: an IMU
    or contact sensor whose system no ``<gazebo>`` block loads (it then
    works only in a world that loads it; ``empty.sdf`` loads the contact
    system but not the IMU one), and a contact sensor whose topic is set
    on ``<sensor>``, which Gazebo ignores for contacts.

    Parameters
    ----------
    urdf : str or xml.etree.ElementTree.Element
        URDF text or its root element, xacro already expanded.

    Returns
    -------
    list of GzPluginIssue
        Empty when nothing is wrong.
    """
    from skrobot.urdf.ros_config.gazebo_generator import GZ_LINT_ERROR
    from skrobot.urdf.ros_config.gazebo_generator import GZ_LINT_WARNING
    from skrobot.urdf.ros_config.gazebo_generator import GzPluginIssue

    root = _parse(urdf)
    links = {el.get("name") for el in root.findall("link")}
    joints = {el.get("name") for el in root.findall("joint")}
    loaded = {plugin.get("name") for plugin in root.iter("plugin")}
    issues = []
    for gazebo in root.findall("gazebo"):
        reference = gazebo.get("reference")
        for sensor in gazebo.findall("sensor"):
            label = "sensor {!r}".format(sensor.get("name", ""))
            if reference is None:
                issues.append(GzPluginIssue(
                    GZ_LINT_ERROR, sensor.get("name", ""),
                    "{} is in a <gazebo> block with no reference link".format(label)))
                continue
            if reference not in links and reference not in joints:
                issues.append(GzPluginIssue(
                    GZ_LINT_ERROR, reference,
                    "{} is on {!r}, which is no link or joint of the URDF".format(
                        label, reference)))
                continue
            spec = GZ_SENSOR_TYPES.get(sensor.get("type"))
            if spec is None:
                continue
            if spec["system_name"] not in loaded:
                issues.append(GzPluginIssue(
                    GZ_LINT_WARNING, spec["system_filename"],
                    "{} needs the '{}' system, which no <gazebo> block loads: it "
                    "publishes only in a world that loads it".format(
                        label, spec["system_filename"])))
            if sensor.get("type") != "contact" or reference not in links:
                continue
            if sensor.find("topic") is not None and sensor.find("contact/topic") is None:
                issues.append(GzPluginIssue(
                    GZ_LINT_WARNING, sensor.findtext("topic", ""),
                    "{}: a contact sensor ignores <sensor><topic>; set "
                    "<contact><topic>".format(label)))
            target = gz_lumped_link(root, reference)
            available = set()
            for name in links:
                if gz_lumped_link(root, name) == target:
                    available.update(gz_collision_names(root, name))
            for collision in sensor.findall("contact/collision"):
                value = (collision.text or "").strip()
                if value not in available:
                    issues.append(GzPluginIssue(
                        GZ_LINT_ERROR, value,
                        "{}: Gazebo has no collision {!r} on link {!r}, so the sensor "
                        "reports nothing; its collisions are {}".format(
                            label, value, target, sorted(available))))
    return issues

"""Tests for the gz sim sensor helpers."""

import xml.etree.ElementTree as ET

import pytest
import yaml

from skrobot.urdf.ros_config import build_gz_sensor_elements
from skrobot.urdf.ros_config import generate_ros_gz_bridge_yaml
from skrobot.urdf.ros_config import gz_collision_names
from skrobot.urdf.ros_config import GZ_LINT_ERROR
from skrobot.urdf.ros_config import GZ_LINT_WARNING
from skrobot.urdf.ros_config import gz_lumped_link
from skrobot.urdf.ros_config import gz_sensor_bridge_topics
from skrobot.urdf.ros_config import GzSensor
from skrobot.urdf.ros_config import lint_gz_plugins
from skrobot.urdf.ros_config import lint_gz_sensors


_INERTIAL = ('<inertial><mass value="1"/>'
             '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>')
_BOX = '<geometry><box size="1 1 1"/></geometry>'


def _link(name, *collision_names):
    collisions = "".join(
        "<collision>{}</collision>".format(_BOX) if c is None
        else '<collision name="{}">{}</collision>'.format(c, _BOX)
        for c in collision_names)
    return '<link name="{}">{}{}</link>'.format(name, collisions, _INERTIAL)


def _joint(name, parent, child, kind="fixed"):
    limit = ('<limit lower="-1" upper="1" effort="1" velocity="1"/>'
             if kind == "revolute" else "")
    return ('<joint name="{}" type="{}"><parent link="{}"/><child link="{}"/>{}</joint>'
            .format(name, kind, parent, child, limit))


def _robot(*parts):
    return '<robot name="r">{}</robot>'.format("".join(parts))


# Each case's expected names are what Gazebo Harmonic's `gz sdf -p` printed
# for that URDF, all of the merged link's collisions in order.
@pytest.mark.parametrize("urdf, target, expected", [
    (_robot(_link("a", None, None)), "a", ["a_collision", "a_collision_1"]),
    (_robot(_link("a", "c1", "c2")), "a",
     ["a_fixed_joint_lump__c1_collision", "a_fixed_joint_lump__c2_collision_1"]),
    (_robot(_link("a", None, "x", None)), "a",
     ["a_collision", "a_fixed_joint_lump__x_collision_1", "a_collision_2"]),
    (_robot(_link("a"), _link("b", None), _joint("j", "a", "b")), "a",
     ["a_fixed_joint_lump__b_collision"]),
    # depth first, siblings in joint-name order (not link or document order)
    (_robot(_link("a", None), _link("b", None), _link("z", None), _link("c", None),
            _joint("jab", "a", "b"), _joint("jbz", "b", "z"), _joint("jac", "a", "c")), "a",
     ["a_collision", "a_fixed_joint_lump__b_collision_1",
      "a_fixed_joint_lump__z_collision_2", "a_fixed_joint_lump__c_collision_3"]),
    (_robot(_link("a", None), _link("p", None), _link("q", None),
            _joint("zz", "a", "p"), _joint("aa", "a", "q")), "a",
     ["a_collision", "a_fixed_joint_lump__q_collision_1",
      "a_fixed_joint_lump__p_collision_2"]),
    # a moving joint starts a link of its own
    (_robot(_link("a", None), _link("m", None), _link("n", None, None),
            _joint("am", "a", "m", "revolute"), _joint("mn", "m", "n")), "m",
     ["m_collision", "m_fixed_joint_lump__n_collision_1",
      "m_fixed_joint_lump__n_collision_2"]),
])
def test_collision_names_match_gz_sdf(urdf, target, expected):
    root = ET.fromstring(urdf)
    merged = [name for link in root.findall("link")
              if gz_lumped_link(root, link.get("name")) == target
              for name in gz_collision_names(root, link.get("name"))]
    assert sorted(merged) == sorted(expected)


def test_lumped_link_stops_at_world_and_preserved_joints():
    urdf = _robot(_link("world"), _link("a", None), _link("b", None), _link("c", None),
                  _joint("w", "world", "a"), _joint("ab", "a", "b"), _joint("bc", "b", "c"),
                  '<gazebo reference="bc"><preserveFixedJoint>true</preserveFixedJoint></gazebo>')
    assert gz_lumped_link(urdf, "a") == "a"
    assert gz_lumped_link(urdf, "b") == "a"
    assert gz_lumped_link(urdf, "c") == "c"
    assert gz_collision_names(urdf, "c") == ["c_collision"]
    with pytest.raises(ValueError):
        gz_lumped_link(urdf, "nope")


def _sensor_robot():
    return _robot(_link("base", None), _link("imu_frame"), _link("foot", None),
                  _joint("imu_joint", "base", "imu_frame"),
                  _joint("foot_joint", "base", "foot"))


def test_sensor_elements():
    urdf = _sensor_robot()
    sensors = [GzSensor("body_imu", "imu", "imu_frame", update_rate=200),
               GzSensor("foot_contact", "contact", "foot", topic="feet/left")]
    elements = build_gz_sensor_elements(urdf, sensors)
    assert [el.get("reference") for el in elements] == ["imu_frame", "foot", None]
    imu = elements[0].find("sensor")
    assert imu.get("type") == "imu"
    assert imu.findtext("topic") == "/body_imu"
    assert imu.findtext("update_rate") == "200"
    assert imu.findtext("gz_frame_id") == "imu_frame"
    contact = elements[1].find("sensor")
    assert [c.text for c in contact.findall("contact/collision")] == \
        ["base_fixed_joint_lump__foot_collision_1"]
    assert contact.findtext("contact/topic") == "/feet/left"
    assert contact.find("topic") is None
    assert sorted(p.get("filename") for p in elements[2].findall("plugin")) == \
        ["gz-sim-contact-system", "gz-sim-imu-system"]

    root = ET.fromstring(urdf)
    root.extend(elements)
    assert lint_gz_sensors(root) == []
    assert lint_gz_plugins(root) == []

    bridge = yaml.safe_load(generate_ros_gz_bridge_yaml(gz_sensor_bridge_topics(sensors)))
    assert [(e["ros_topic_name"], e["gz_topic_name"], e["ros_type_name"], e["direction"])
            for e in bridge[1:]] == [
        ("/body_imu", "/body_imu", "sensor_msgs/msg/Imu", "GZ_TO_ROS"),
        ("/feet/left", "/feet/left", "ros_gz_interfaces/msg/Contacts", "GZ_TO_ROS")]


def test_no_sensors_no_elements():
    assert build_gz_sensor_elements(_sensor_robot(), []) == []


@pytest.mark.parametrize("sensors", [
    [GzSensor("s", "imu", "missing")],
    [GzSensor("s", "contact", "imu_frame")],  # no collision
    [GzSensor("s", "imu", "base"), GzSensor("s", "imu", "foot")],
    [GzSensor("a", "imu", "base", topic="/t"), GzSensor("b", "imu", "foot", topic="t")],
])
def test_sensor_elements_reject(sensors):
    with pytest.raises(ValueError):
        build_gz_sensor_elements(_sensor_robot(), sensors)


@pytest.mark.parametrize("kwargs", [
    dict(name="bad name", type="imu", link="a"),
    dict(name="s", type="camera", link="a"),
    dict(name="s", type="imu", link=""),
    dict(name="s", type="imu", link="a", update_rate=0),
])
def test_sensor_rejects_bad_fields(kwargs):
    with pytest.raises(ValueError):
        GzSensor(**kwargs)


def _lint(extra):
    return [(issue.severity, issue.value)
            for issue in lint_gz_sensors(_robot(_link("base", None), _link("foot", None),
                                                _joint("foot_joint", "base", "foot"), extra))]


def test_lint_flags_a_contact_sensor_on_a_urdf_collision_name():
    assert _lint('<gazebo reference="foot"><sensor name="c" type="contact">'
                 '<contact><collision>foot_collision</collision><topic>/c</topic></contact>'
                 '</sensor></gazebo>'
                 '<gazebo><plugin filename="gz-sim-contact-system" '
                 'name="gz::sim::systems::Contact"/></gazebo>') == \
        [(GZ_LINT_ERROR, "foot_collision")]


def test_lint_flags_missing_system_unknown_link_and_ignored_topic():
    issues = _lint('<gazebo reference="base"><sensor name="i" type="imu"/></gazebo>'
                   '<gazebo reference="gone"><sensor name="g" type="imu"/></gazebo>'
                   '<gazebo reference="foot"><sensor name="c" type="contact"><topic>/c</topic>'
                   '<contact><collision>base_fixed_joint_lump__foot_collision_1</collision>'
                   '</contact></sensor></gazebo>')
    assert (GZ_LINT_WARNING, "gz-sim-imu-system") in issues
    assert (GZ_LINT_ERROR, "gone") in issues
    assert (GZ_LINT_WARNING, "/c") in issues
    assert (GZ_LINT_WARNING, "gz-sim-contact-system") in issues
    assert len(issues) == 4

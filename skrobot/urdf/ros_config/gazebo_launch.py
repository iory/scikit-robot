"""
Gazebo (gz sim) launch file generator.

Writes the ``launch/*.launch.py`` that runs a robot description in gz sim
under gz_ros2_control: Gazebo with a world, a ros_gz_bridge for
``/clock`` (and whatever else its config lists), robot_state_publisher,
``ros_gz_sim create`` to spawn the robot, and the controller spawner once
the robot exists.  It is independent of MoveIt: any package that ships a
URDF or xacro plus a ros2_control controllers config can use it.
"""

from __future__ import annotations

from pathlib import Path
from string import Template
from typing import Mapping
from typing import Sequence

from skrobot.data import data_dir


_TEMPLATE = Path(data_dir) / "ros_config_templates" / "gz_sim.launch.py.template"

# Launch arguments the generated file declares itself; a xacro argument of
# the same name would be declared twice.
_RESERVED_LAUNCH_ARGUMENTS = ("gui", "rviz")

# exec_depend entries the generated launch file needs at run time, for the
# package.xml of a package shipping it.  Each is one the launch file
# imports or starts a node from.
GZ_SIM_EXEC_DEPENDS = (
    "ros_gz_sim",
    "ros_gz_bridge",
    "gz_ros2_control",
    "robot_state_publisher",
    "controller_manager",
    "xacro",
)

DEFAULT_GZ_WORLD = "empty.sdf"
DEFAULT_BRIDGE_CONFIG = "config/ros_gz_bridge.yaml"
DEFAULT_CONTROLLER_MANAGER = "/controller_manager"


def generate_gz_sim_launch(
    package_name: str,
    robot_name: str,
    description_file: str,
    xacro_args: Mapping[str, str] | None = None,
    controllers: Sequence[str] = ("joint_state_broadcaster",),
    spawn_pose: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    world: str = DEFAULT_GZ_WORLD,
    bridge_config: str = DEFAULT_BRIDGE_CONFIG,
    rviz_config: str | None = None,
    controller_manager: str = DEFAULT_CONTROLLER_MANAGER,
    after_controllers_launch: str | None = None,
) -> str:
    """
    Generate a ROS 2 launch file running a robot in Gazebo (gz sim).

    The robot is spawned with ``ros_gz_sim create`` from the
    ``robot_description`` topic, and the controllers are spawned when
    that ``create`` process exits successfully (an ``OnProcessExit``
    handler, not a fixed delay); a failed ``create`` shuts the launch
    down instead of leaving the spawner waiting forever.  Likewise
    ``after_controllers_launch`` (MoveIt's move_group, say) is included
    when the spawner exits successfully, i.e. once every controller is
    active.

    Parameters
    ----------
    package_name : str
        ROS package the launch file is installed in; every relative path
        below is resolved against its share directory at launch time.
    robot_name : str
        Model name in Gazebo.
    description_file : str
        Robot description relative to the package share, e.g.
        ``'urdf/robot.urdf'`` or ``'urdf/robot_control.urdf.xacro'``.  A
        ``.xacro`` file is expanded by xacro at launch time; a plain URDF
        has its ``$(find <pkg>)`` directives resolved.  Either way it
        must carry the gz_ros2_control ``<gazebo>`` plugin (see
        :func:`~skrobot.urdf.ros_config.gazebo_generator.lint_gz_plugins`).
    xacro_args : mapping of str to str, optional
        ``name:=value`` arguments for xacro, e.g. ``{'plugin':
        'gz_ros2_control/GazeboSimSystem'}``.  Each also becomes a launch
        argument defaulting to the value given.  Only valid with a
        ``.xacro`` description.
    controllers : sequence of str
        Controllers to spawn, in order (a joint state broadcaster first,
        typically).  They must be defined in the controllers config the
        gz_ros2_control plugin loads.  Empty spawns none.
    spawn_pose : sequence of float
        ``(x, y, z, roll, pitch, yaw)`` the robot is spawned at.
    world : str
        World passed to ``gz sim``: a name on ``GZ_SIM_RESOURCE_PATH``
        such as ``'empty.sdf'``, or an absolute path.
    bridge_config : str
        ros_gz_bridge ``config_file`` relative to the package share (see
        :func:`~skrobot.urdf.ros_config.gazebo_generator.generate_ros_gz_bridge_yaml`).
    rviz_config : str, optional
        RViz config relative to the package share.  When given, RViz
        starts with the controllers (``rviz:=false`` turns it off).
    controller_manager : str
        Controller manager node gz_ros2_control starts.
    after_controllers_launch : str, optional
        Launch file relative to the package share, included with
        ``use_sim_time:=true`` once the controllers are active (right
        after the spawn when there are none).  Launch arguments given to
        the generated file (``rviz:=false``, say) reach it too.

    Returns
    -------
    str
        Python source of the launch file.

    Raises
    ------
    ValueError
        On ``xacro_args`` for a non-xacro description, a xacro argument
        named like one of the launch file's own arguments, or a spawn
        pose that is not six numbers.
    """
    is_xacro = description_file.endswith(".xacro")
    if xacro_args and not is_xacro:
        raise ValueError(
            "xacro_args given, but {!r} is not a .xacro file".format(description_file))
    xacro_args = {str(k): str(v) for k, v in (xacro_args or {}).items()}
    clashing = sorted(set(xacro_args) & set(_RESERVED_LAUNCH_ARGUMENTS))
    if clashing:
        raise ValueError(
            "xacro argument(s) {} clash with the launch file's own "
            "argument(s) of the same name".format(clashing))
    spawn_pose = tuple(float(v) for v in spawn_pose)
    if len(spawn_pose) != 6:
        raise ValueError(
            "spawn_pose must be (x, y, z, roll, pitch, yaw), got {} values".format(len(spawn_pose)))

    rviz_doc = "  rviz:=false  do not start RViz\n" if rviz_config is not None else ""
    after_doc = ("  (arguments are passed on to {})\n".format(after_controllers_launch)
                 if after_controllers_launch is not None else "")
    xacro_doc = "".join(
        "  {}:=...  xacro argument (default {})\n".format(name, value)
        for name, value in xacro_args.items())
    with open(_TEMPLATE, encoding="utf-8") as f:
        template = Template(f.read())
    return template.substitute(
        package_name=repr(package_name),
        robot_name=repr(robot_name),
        description_file=repr(description_file),
        xacro_args=repr(xacro_args),
        controllers=repr(list(controllers)),
        controller_manager=repr(controller_manager),
        spawn_pose=repr(spawn_pose),
        world=repr(world),
        bridge_config=repr(bridge_config),
        rviz_config=repr(rviz_config),
        after_controllers_launch=repr(after_controllers_launch),
        rviz_doc=rviz_doc,
        after_doc=after_doc,
        xacro_doc=xacro_doc,
    )


def write_gz_sim_launch(output_path: str | Path, **kwargs) -> Path:
    """
    Write :func:`generate_gz_sim_launch` output to a file.

    Parameters
    ----------
    output_path : str or Path
        Destination, e.g. ``<package>/launch/gz_sim.launch.py``.  Parent
        directories are created.
    **kwargs
        Arguments of :func:`generate_gz_sim_launch`.

    Returns
    -------
    Path
        ``output_path``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(generate_gz_sim_launch(**kwargs), encoding="utf-8")
    return output_path

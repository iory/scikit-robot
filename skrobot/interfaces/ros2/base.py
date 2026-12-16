import copy
from functools import partial
from functools import reduce
from logging import getLogger
from numbers import Number
import time

import action_msgs.msg
import control_msgs.action
import control_msgs.msg
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
import trajectory_msgs.msg

from skrobot.interfaces.base import RobotInterfaceBase
from skrobot.model import LinearJoint
from skrobot.model import RotationalJoint


logger = getLogger(__name__)


def _flatten(xlst):
    """Flatten list.

    Parameters
    ----------
    xlst : list of object
        [[c1], [c2], ..., [cn]]

    Returns
    -------
    flatten list : list of object
        [c1, c2, ..., cn]
    """
    return reduce(lambda x, y: x + y, xlst)


# Seconds without a joint_states message after which a timeout log calls
# the topic silent and suggests checking the robot / simulator.
_JOINT_STATES_SILENT_AFTER = 1.0
# How many not-updated joints a timeout log lists by name before it
# abbreviates the rest as "... (+N more)".
_MAX_LOGGED_NOT_UPDATED_JOINTS = 5


class ROS2RobotInterfaceBase(RobotInterfaceBase, Node):

    """ROS2RobotInterface is a class for interacting with a real robot.

    ROS2RobotInterface is a class for interacting with a real robot through
    JointTrajectoryAction servers and JointState topics.

    It is both a :class:`skrobot.interfaces.base.RobotInterfaceBase` and an
    ``rclpy.node.Node``. The calls it had before keep their behaviour: in
    particular ``self.robot`` mirrors the measured joint states through the
    model (so it is clamped into the URDF limits), and ``potentio_vector()``
    and ``angle_vector()`` return the model's angles. The base class adds
    the unclamped view: :meth:`measured_angle_vector`,
    :meth:`measured_joint_angles` and :meth:`outside_limits` report the
    joint_states values as published. ``servo_on`` / ``servo_off`` raise
    ``NotImplementedError`` unless a subclass implements ``_set_servo``.
    """

    def __init__(self, robot,
                 default_controller='default_controller',
                 joint_states_topic='joint_states',
                 joint_states_queue_size=1,
                 controller_timeout=3,
                 namespace=None,
                 node_name='robot_interface',
                 wait_for_joint_states=False,
                 joint_states_timeout=10.0):
        """Initialization of RobotInterface

        Parameters
        ----------
        robot : robot_model.RobotModel
            instance of robotmodel
        default_controller : TODO
            TODO
        joint_states_topic : string
            topic name of joint_states
        joint_states_queue_size : int
            queue size of joint_states
        controller_timeout : int
            time out
        namespace : string or None
            namespace of controller
        node_name : string
            name of the ROS2 node
        wait_for_joint_states : bool
            If True, block in ``__init__`` until at least one ``JointState``
            message is received on ``joint_states_topic``. This makes the
            instance immediately usable for ``angle_vector`` / ``update_robot_state``
            without manual polling. Default is False to preserve backwards
            compatibility — set to True when you want the constructor to fail
            fast on misconfigured topics. Has no effect when an executor is
            not spinning the node externally; in that case rclpy.spin_once
            is used to drain pending messages.
        joint_states_timeout : float
            Timeout in seconds for the ``wait_for_joint_states`` option.

        """
        # Two parents with different constructor arguments: initialise each
        # explicitly (a cooperative super() chain would hand Node the robot).
        Node.__init__(self, node_name)
        RobotInterfaceBase.__init__(self, copy.deepcopy(robot))

        self.robot_state = dict()
        self.moving_status = dict()
        self.prev_moving_status = dict()
        self.controller_timeout = controller_timeout
        self.joint_action_enable = True
        self.namespace = namespace
        self._joint_state_msg = None
        # Joint names actually seen on the joint_states topic. Used to filter
        # which joints wait_until_update_all_joints actually waits for, so
        # that joints declared in the URDF but never published (e.g. gripper
        # finger joints when the gripper node is not running) do not cause
        # an indefinite wait.
        self._received_joint_names = set()
        # time.monotonic() of the last joint_states message, so a timeout
        # can say whether the topic has gone silent (robot / simulator
        # stopped) or is still publishing.
        self._last_joint_state_time = None
        self._not_updated_joints = []
        self._timeout_reason = ""

        if self.namespace:
            topic_name = f'{self.namespace}/{joint_states_topic}'
        else:
            topic_name = joint_states_topic
        self._joint_states_topic_name = topic_name

        self.joint_state_sub = self.create_subscription(
            JointState,
            topic_name,
            self.joint_state_callback,
            joint_states_queue_size
        )

        if wait_for_joint_states:
            self._wait_for_first_joint_state(joint_states_timeout)

        # Action clients and subscriptions add_controller created, so that
        # set_robot can take them down before building the new ones.
        self._controller_entities = []
        self._robot_changed_callbacks = []
        self.controller_table = {}
        self.controller_param_table = {}
        self.controller_type = default_controller
        self.controller_actions = self.add_controller(
            self.controller_type, create_actions=True, joint_enable_check=True)

    def set_robot(self, robot, cancel_motion=True):
        """Replace the robot model while the interface is running.

        For a robot whose joints or kinematics change at runtime -- a tool
        change, a module attached or removed -- the model, the joint-state
        bookkeeping and the controllers have to change together: every
        angle-vector of this interface is indexed by ``robot.joint_list``, and
        the controllers come from :meth:`default_controller`, which subclasses
        compute from that model. Replacing only ``self.robot`` would send the
        new model's angles to the old controllers in the old order.

        Parameters
        ----------
        robot : skrobot.model.RobotModel
            The new model; copied, as in ``__init__``.
        cancel_motion : bool
            Cancel every goal in flight first (default). A trajectory planned
            for the old model has no meaning for the new one.

        Returns
        -------
        skrobot.model.RobotModel
            The model that was replaced.
        """
        if cancel_motion:
            self.cancel_angle_vector()
        old = self.robot
        for entity in self._controller_entities:
            if isinstance(entity, ActionClient):
                entity.destroy()
            else:
                self.destroy_subscription(entity)
        self._controller_entities = []
        self.robot = copy.deepcopy(robot)
        self.robot_state = dict()
        self.moving_status = dict()
        self.prev_moving_status = dict()
        self._not_updated_joints = []
        if self._joint_state_msg is not None:
            # Re-file the latest joint_states against the new joint list, and
            # put them in the model: a fresh model holds every joint at its
            # default angle, and anything built from robot.angle_vector() --
            # angle_vector_from_names, for one -- would command those.
            self.joint_state_callback(self._joint_state_msg)
            self.update_robot_state()
        self.joint_action_enable = True
        self.controller_table = {}
        self.controller_param_table = {}
        self.controller_actions = self.add_controller(
            self.controller_type, create_actions=True, joint_enable_check=True)
        for callback in list(self._robot_changed_callbacks):
            callback(old, self.robot)
        return old

    def add_robot_changed_callback(self, callback):
        """Call ``callback(old_robot, new_robot)`` after each :meth:`set_robot`.

        For code that holds the model (or links and joints of it): after a
        change those are the old model's and must be fetched again from
        ``self.robot``.
        """
        self._robot_changed_callbacks.append(callback)

    def _check_time(self, time, fastest_time, time_scale):
        """Check and Return send angle vector time

        Parameters
        ----------
        time : float or None or list of tuple
            time of send angle vector.
        fastest_time : float
            fastest time
        time_scale : float
            Time will use 1/time_scale of the fastest speed.
            time_scale must be >=1.

        Returns
        -------
        time : float
            time of send angle vector.
        """
        if time_scale < 1:
            raise ValueError(
                'time_scale must be >=1, but given: {}'.format(time_scale))
        if isinstance(time, Number):
            if isinstance(fastest_time, list) and len(fastest_time) > 0:
                joints_violating_minimum_time = []
                org_time = time
                for fastest_time_each_joint, joint_name in fastest_time:
                    if time < fastest_time_each_joint:
                        joints_violating_minimum_time.append(joint_name)
                        time = max(time, fastest_time_each_joint)
                if len(joints_violating_minimum_time) > 0:
                    self.get_logger().warn(
                        'Time has been changed from {} to {} '.format(
                            org_time, time)
                        + 'due to joint velocity limit. '
                        + 'Make sure that joint limit is correctly set in urdf'
                        + ' and the following joints had requested times'
                        + ' shorter than the minimum allowed: {}'.format(
                            joints_violating_minimum_time))
                return time
            if time < fastest_time:
                self.get_logger().warn(
                    'Time has been changed from {} to {} '
                    'due to joint velocity limit. '
                    'Make sure that joint limit is correctly set in urdf'.
                    format(time, fastest_time))
                time = fastest_time
        elif time is None:
            if isinstance(fastest_time, list) and len(fastest_time) > 0:
                fastest_time = max([t for t, _ in fastest_time])
            time = time_scale * fastest_time
            self.get_logger().warn(
                'Time of send angle vector is set to {}. '
                'If the speed seems slow, check if '
                'joint velocity limit is correctly set in urdf'.
                format(time))
        else:
            raise ValueError(
                'time is invalid type. {}'.format(time))
        return time

    def _wait_for_first_joint_state(self, timeout):
        """Spin the node until a JointState is received or timeout elapses."""
        deadline = time.time() + timeout
        while self._joint_state_msg is None and time.time() < deadline:
            try:
                rclpy.spin_once(self, timeout_sec=0.1)
            except Exception:
                # If an external executor is already spinning this node,
                # spin_once raises. Just yield and let it deliver the message.
                time.sleep(0.05)
        if self._joint_state_msg is None:
            raise TimeoutError(
                "No JointState received on '{}' within {:.1f}s. "
                "Check that joint_state_publisher / joint_state_broadcaster "
                "are running and that the topic name / namespace matches."
                .format(self._joint_states_topic_name, timeout))

    @staticmethod
    def _stamp_nanoseconds(ts):
        if ts is None:
            return None
        if hasattr(ts, 'nanoseconds'):
            return ts.nanoseconds
        if hasattr(ts, 'sec') and hasattr(ts, 'nanosec'):
            return ts.sec * 1_000_000_000 + ts.nanosec
        return None

    def wait_until_update_all_joints(self, tgt_tm, timeout=3.0):
        """Wait until joints seen on joint_states have timestamps > tgt_tm.

        Only joints that have ever been received on the joint_states topic
        are considered (see ``_received_joint_names``). Joints declared in
        the URDF but never published — e.g. finger joints when the gripper
        node is not running — are ignored, so this method does not hang
        when a subset of the URDF is being driven.

        Parameters
        ----------
        tgt_tm : rclpy.time.Time, builtin_interfaces.msg.Time, bool, or None
            Target time. If True / None, uses the current ROS time (i.e. waits
            for any joint_state newer than now).
        timeout : float
            Maximum seconds to wait. ``0`` or ``None`` waits forever.

        Returns
        -------
        bool
            True if all received joints have a stamp newer than ``tgt_tm``
            within the timeout, False otherwise. The reason for a False
            return is recorded in ``self._timeout_reason``.
        """
        self._not_updated_joints = []
        self._timeout_reason = "wait_until_update_all_joints did not complete"

        initial_time = self._stamp_nanoseconds(tgt_tm)
        if initial_time is None:
            initial_time = self.get_clock().now().nanoseconds

        start = time.time()
        while True:
            if 'stamp_list' in self.robot_state and self._received_joint_names:
                names = self.robot_state['name']
                stamps = self.robot_state['stamp_list']
                check_results = []
                for i, name in enumerate(names):
                    if name in self._received_joint_names:
                        ts_ns = self._stamp_nanoseconds(stamps[i])
                        check_results.append(
                            ts_ns is not None and ts_ns > initial_time)
                if check_results and all(check_results):
                    self._timeout_reason = ""
                    return True

            if not self.context.ok():
                self._timeout_reason = (
                    "ROS context shut down before joint_states were updated")
                return False
            if timeout and (time.time() - start) > timeout:
                self._set_timeout_reason(initial_time)
                logger.warning(
                    "wait_until_update_all_joints timeout (%.1f s): %s",
                    timeout, self._timeout_log_detail())
                return False
            time.sleep(0.005)

    def _joint_states_reception_summary(self):
        """Describe when joint_states was last received, for timeout logs.

        Returns
        -------
        summary : str
            Names the subscribed topic and how long it has been silent, with
            a hint to check the robot / simulator when it is silent.
        silent : bool
            True if nothing was ever received or the topic has been quiet
            for longer than ``_JOINT_STATES_SILENT_AFTER``.
        """
        topic = self.joint_state_sub.topic_name
        if self._last_joint_state_time is None:
            return ("no message on {} (never received). "
                    "Is the robot or the simulator running?".format(topic),
                    True)
        age = time.monotonic() - self._last_joint_state_time
        if age > _JOINT_STATES_SILENT_AFTER:
            return ("no message on {} for {:.1f} s. "
                    "Is the robot or the simulator running?".format(
                        topic, age), True)
        return "last message on {} {:.1f} s ago.".format(topic, age), False

    def _timeout_log_detail(self):
        """Build the body of the wait_until_update_all_joints timeout log.

        When the topic is silent every joint is trivially not updated, so
        only the silence is reported.  Otherwise the not-updated joints are
        appended, abbreviated so the line stays readable.  The full list
        stays in ``self._not_updated_joints``.

        Returns
        -------
        str
            Text following ``timeout (N s): `` in the log line.
        """
        summary, silent = self._joint_states_reception_summary()
        if silent:
            return summary
        not_updated = self._not_updated_joints
        if not not_updated:
            return '{} {}'.format(summary, self._timeout_reason)
        n_received = sum(1 for name in self.robot_state.get('name', [])
                         if name in self._received_joint_names)
        if len(not_updated) == n_received:
            return '{} Not updated joints: all {}'.format(
                summary, len(not_updated))
        shown = not_updated[:_MAX_LOGGED_NOT_UPDATED_JOINTS]
        rest = len(not_updated) - len(shown)
        listed = ', '.join(shown)
        if rest > 0:
            listed += ', ... (+{} more)'.format(rest)
        return '{} Not updated joints: {}'.format(summary, listed)

    def _set_timeout_reason(self, initial_time):
        """Populate self._timeout_reason for diagnostic logging."""
        if 'stamp_list' not in self.robot_state \
                or 'name' not in self.robot_state:
            self._timeout_reason = (
                "No joint_states message received. robot_state keys: {}"
                .format(list(self.robot_state.keys())))
            return
        stamps = self.robot_state['stamp_list']
        names = self.robot_state['name']
        if not names or not stamps:
            self._timeout_reason = (
                "joint_names or stamp_list is empty. "
                "len(joint_names)={}, len(stamp_list)={}"
                .format(len(names), len(stamps)))
            return
        for name, ts in zip(names, stamps):
            if name not in self._received_joint_names:
                continue
            ts_ns = self._stamp_nanoseconds(ts)
            if ts_ns is None or ts_ns <= initial_time:
                self._not_updated_joints.append(name)
        if self._not_updated_joints:
            self._timeout_reason = (
                "Not updated joints: {}".format(self._not_updated_joints))
        else:
            self._timeout_reason = (
                "All received joints have stamps but none newer than "
                "initial_time. Check use_sim_time / clock alignment.")

    # ------------------------------------------------------------------
    # RobotInterfaceBase plumbing
    # ------------------------------------------------------------------

    def _init_controllers(self, controllers, controller_type):
        # Controller groups come from the action servers add_controller
        # connects to (controller_param_table), not from the constructor.
        pass

    @property
    def _controllers(self):
        """``{controller_type: [joint names]}`` from controller_param_table."""
        table = getattr(self, 'controller_param_table', {})
        groups = {}
        for controller_type, params in table.items():
            names = []
            for param in params:
                names.extend(n for n in param['joint_names']
                             if n not in names)
            groups[controller_type] = names
        return groups

    def _read_joint_state(self):
        if 'name' not in self.robot_state:
            return {}
        return {name: float(position) for name, position in zip(
                    self.robot_state['name'], self.robot_state['position'])
                if name in self._received_joint_names}

    def _send_trajectory(self, controller_type, joint_names, positions,
                         velocities, times, start_time):
        joint_names = list(joint_names)
        cacts = self.controller_table[controller_type]
        params = self.controller_param_table[controller_type]
        for action, param in zip(cacts, params):
            names = [n for n in param['joint_names'] if n in joint_names]
            if not names:
                continue
            cols = [joint_names.index(n) for n in names]
            points = [(positions[i, cols], velocities[i, cols], times[i])
                      for i in range(len(times))]
            self._send_follow_joint_trajectory(
                action, names, start_time, points)

    def _is_interpolating(self, controller_type):
        return any(action.is_interpolating()
                   for action in self.controller_table[controller_type])

    def _cancel(self, controller_type):
        for action in self.controller_table[controller_type]:
            action.cancel_all_goals()

    def _wait_interpolation(self, controller_type, timeout):
        self.wait_interpolation(controller_type, timeout=timeout or 0,
                                wait_for_state_update=False)

    def set_robot_state(self, key, msg):
        self.robot_state[key] = msg

    def set_moving_status(self, key, msg):
        """Update the moving status based on follow_joint_trajectory.

        While the robot is moving, the latest goal status is ACTIVE (1).
        When the goal is achieved, its status changes to SUCCEEDED (4).
        """
        moving = any(
            goal_status.status in (action_msgs.msg.GoalStatus.STATUS_EXECUTING,
                                   action_msgs.msg.GoalStatus.STATUS_CANCELING)
            for goal_status in msg.status_list
        )
        if moving:
            self.moving_status[key] = True
            self.prev_moving_status[key] = True
        elif self.prev_moving_status.get(key, False):
            self.moving_status[key] = True
            self.prev_moving_status[key] = False
        else:
            self.moving_status[key] = False

    def update_robot_state(self, wait_until_update=False):
        """Update the robot model from the latest joint_states.

        Parameters
        ----------
        wait_until_update : bool, rclpy.time.Time, or float
            If truthy, wait via :meth:`wait_until_update_all_joints` for a
            joint_state newer than this time (or "now" when True) before
            applying the update. Useful right after :meth:`wait_interpolation`
            to avoid reading state from before motion completion.

        Returns
        -------
        bool
            True if the model was updated, False if no joint_states have been
            received yet or wait_until_update timed out. ``self._timeout_reason``
            holds a description in the False case.
        """
        if wait_until_update:
            if not self.wait_until_update_all_joints(wait_until_update):
                return False
        if not self.robot_state:
            self._timeout_reason = (
                "robot_state is empty (no joint_states callback received)")
            return False
        joint_names = self.robot_state['name']
        positions = self.robot_state['position']
        velocities = self.robot_state['velocity']
        efforts = self.robot_state['effort']
        joint_num = len(joint_names)
        if not (joint_num == len(velocities)):
            velocities = np.zeros(joint_num)
        if not (joint_num == len(efforts)):
            efforts = np.zeros(joint_num)
        for jn, position, velocity, effort in zip(
                joint_names,
                positions,
                velocities,
                efforts):
            if not hasattr(self.robot, jn):
                continue
            joint = getattr(self.robot, jn)
            joint.joint_angle(position)
            joint.joint_velocity = velocity
            joint.joint_torque = effort
        return True

    def joint_state_callback(self, msg):
        self._joint_state_msg = msg
        self._last_joint_state_time = time.monotonic()
        # Track every joint name we have ever seen on this topic so that
        # wait_until_update_all_joints only waits for joints that are
        # actually being published.
        self._received_joint_names.update(msg.name)
        # The measured state of RobotInterfaceBase: positions as published,
        # by name, without the model's clamping.
        if len(msg.name) == len(msg.position):
            for name, position in zip(msg.name, msg.position):
                self._measured[name] = float(position)

        if 'name' in self.robot_state:
            robot_state_names = self.robot_state['name']
        else:
            # Pre-allocate the state slots from the URDF model, not from the
            # first message — joints arriving from a later publisher (e.g. a
            # gripper node started after the controllers) need their slot to
            # already exist for stamp tracking.
            robot_state_names = [j.name for j in self.robot.joint_list]
            self.robot_state['name'] = robot_state_names
            for key in ['position', 'velocity', 'effort']:
                self.robot_state[key] = np.zeros(len(robot_state_names))
            self.robot_state['stamp_list'] = [None for _ in robot_state_names]

        joint_names = msg.name
        stamp_list = self.robot_state['stamp_list']
        for key in ['position', 'velocity', 'effort']:
            joint_data = getattr(msg, key)
            index = 0
            if len(joint_names) == len(joint_data):
                data = self.robot_state[key]
                for jn in joint_names:
                    # Skip joints not in the robot model (e.g. when a stray
                    # publisher sends names that are not part of the URDF).
                    if jn not in robot_state_names:
                        index += 1
                        continue
                    joint_index = robot_state_names.index(jn)
                    data[joint_index] = joint_data[index]
                    index += 1

                    if key == 'position':
                        stamp_list[joint_index] = msg.header.stamp
        self.robot_state['stamp_list'] = stamp_list
        self.robot_state['name'] = robot_state_names
        self.set_robot_state('stamp', msg.header.stamp)

    def add_controller(self, controller_type, joint_enable_check=True,
                       create_actions=None):
        """Add controller

        Parameters
        ----------
        controller_type : string
            type of contrfoller
        joint_enable_check : bool
            TODO
        create_actions : bool
            TODO

        Returns
        -------
        actions : TODO
            TODO
        """
        tmp_actions = []
        tmp_actions_name = []
        controller_type_actions = {}
        controller_type_params = {}
        if create_actions:
            for controller in self.default_controller():
                controller_action = controller['controller_action']
                if self.namespace is not None:
                    controller_action = '{}/{}'.format(
                        self.namespace,
                        controller_action)
                action = ControllerActionClient(self,
                                                controller_action,
                                                controller['action_type'])
                self._controller_entities.append(action._action_client)
                tmp_actions.append(action)
                tmp_actions_name.append(controller_action)
                if 'controller_type' in controller:
                    controller_type_actions[
                        controller['controller_type']] = [action]
                    controller_type_params[
                        controller['controller_type']] = [controller]
            for action, action_name in zip(tmp_actions, tmp_actions_name):
                if self.controller_timeout is None:
                    self.get_logger().warn(
                        'Waiting for actionlib interface forever '
                        'because controller-timeout is None')
                self.get_logger().info('Waiting for actionlib interface {}'
                                       .format(action_name))
                if not (
                    self.joint_action_enable and action.wait_for_server(
                        timeout_sec=self.controller_timeout)):
                    self.get_logger().warn('{} is not respond, {}_interface is disable'.
                                           format(action, self.robot.name))
                    self.get_logger().warn('make sure that you can run '
                                           "'ros2 topic echo {0}/status' "
                                           "and 'ros2 topic info {0}/status'".
                                           format(action_name))
                    if joint_enable_check:
                        self.joint_action_enable = False
                        return []
                else:
                    self.get_logger().info('Actionlib interface {} is enabled'
                                           .format(action_name))
            for param in self.default_controller():
                # None (or no key): do not subscribe to the controller's
                # state. Nothing in this class reads it; it is only stored
                # in robot_state, and at a controller's 100 Hz or more it
                # costs every other callback of this process time.
                controller_state = param.get('controller_state')
                trajectory_status = '{}/status'.format(
                    param['controller_action'])
                if self.namespace is not None:
                    trajectory_status_topic_name = '{}/{}'.format(
                        self.namespace,
                        trajectory_status)
                else:
                    trajectory_status_topic_name = trajectory_status
                if controller_state is not None:
                    if self.namespace is not None:
                        controller_state_topic_name = '{}/{}'.format(
                            self.namespace,
                            controller_state)
                    else:
                        controller_state_topic_name = controller_state
                    # Bind the key of this controller now. A bare closure
                    # reads the loop variable when a message arrives, so
                    # every subscription would store under the last
                    # controller's key.
                    self._controller_entities.append(self.create_subscription(
                        control_msgs.msg.JointTrajectoryControllerState,
                        controller_state_topic_name,
                        partial(self.set_robot_state, controller_state),
                        10))
                self._controller_entities.append(self.create_subscription(
                    action_msgs.msg.GoalStatusArray,
                    trajectory_status_topic_name,
                    partial(self.set_moving_status, param['controller_type']),
                    10))
        else:
            self.controller_type = controller_type
        self.controller_table[controller_type] = tmp_actions
        self.controller_param_table[controller_type] \
            = self.default_controller()
        self.controller_table.update(controller_type_actions)
        self.controller_param_table.update(controller_type_params)
        return self.controller_table[controller_type]

    def default_controller(self):
        return [dict(
            controller_type='fullbody_controller',
            controller_action='fullbody_controller/'
            'follow_joint_trajectory',
            controller_state='fullbody_controller/state',
            action_type=control_msgs.action.FollowJointTrajectory,
            joint_names=[
                joint.name for joint in self.robot.joint_list])]

    def sub_angle_vector(self, v0, v1):
        """Return subtraction of angle vector

        Parameters
        ----------
        v0 : numpy.ndarray
            angle vector
        v1 : numpy.ndarray
            angle vector

        Returns
        -------
        ret : numpy.ndarray
            Diff of given angle_vector v0 and v1.
        """
        ret = v0 - v1
        for joint in self.robot.joint_list:
            # Only a single-DoF joint without limits is a continuous
            # joint; a planar / floating joint's entries are not wrapped.
            if joint.joint_dof != 1:
                continue
            i = self.robot.angle_vector_index(joint)
            if np.isinf(joint.min_angle) and \
               np.isinf(joint.max_angle):
                ret[i] = ret[i] % (2 * np.pi)
                if ret[i] > np.pi:
                    ret[i] = ret[i] - 2 * np.pi
                elif ret[i] < - np.pi:
                    ret[i] = ret[i] + 2 * np.pi
        return ret

    def angle_vector(self,
                     av=None,
                     time=None,
                     controller_type=None,
                     start_time=0.0,
                     time_scale=5.0,
                     velocities=None):
        """Send joint angle to robot

        Send joint angle to robot. this method returns immediately, so use
        self.wait_interpolation to block until the motion stops.

        Parameters
        ----------
        av : list, numpy.ndarray or dict
            joint angle vector, or ``{joint name: angle}`` for the joints to
            move -- the others keep the model's current angles. A dict does
            not depend on the order of ``robot.joint_list``, which changes
            when the model does (see :meth:`set_robot`).
        time : None or float
            time to goal in [sec]
            if designated time is faster than fastest speed, use fastest speed
            if not specified(None),
            it will use 1 / time_scale of the fastest speed.
        controller_type : string
            controller method name
        start_time : float
            time to start moving
        time_scale : float
            if time is not specified,
            it will use 1/time_scale of the fastest speed.
            time_scale must be >=1. (default: 5.0)

        Returns
        -------
        av : np.ndarray
            angle-vector of real robots
        """
        if av is None:
            self.update_robot_state(wait_until_update=True)
            return self.robot.angle_vector()
        if isinstance(av, dict):
            av = self.angle_vector_from_names(av)
        if controller_type is None:
            controller_type = self.controller_type
        if controller_type not in self.controller_table:
            self.get_logger().warn(
                'controller_type {} not found'.format(controller_type))
            return False

        fastest_time = self.angle_vector_duration(
            self.angle_vector(),
            av,
            controller_type,
            return_joint_names=True)
        time = self._check_time(time, fastest_time, time_scale=time_scale)

        self.robot.angle_vector(av)
        cacts = self.controller_table[controller_type]

        if velocities is not None:
            angle_velocities = velocities
        else:
            angle_velocities = np.zeros_like(av)
        duration = time
        traj_points = [(av, angle_velocities, duration), ]
        controller_params = self.controller_param_table[controller_type]
        for action, controller_param in zip(cacts, controller_params):
            self.send_ros_controller(
                action,
                controller_param['joint_names'],
                start_time,
                traj_points)
        return av

    def angle_vector_from_names(self, angles):
        """An angle vector of the current model with ``angles`` set by name.

        Parameters
        ----------
        angles : dict
            ``{joint name: angle}``.

        Returns
        -------
        numpy.ndarray
            ``robot.angle_vector()`` with those joints replaced.

        Raises
        ------
        KeyError
            If a name is not a joint of the current model: dropping it would
            send a motion without the joint the caller asked to move.
        ValueError
            If a joint left out has never been reported on joint_states: its
            angle in the model is a default, not a pose, and the vector would
            send it there.
        """
        names = [joint.name for joint in self.robot.joint_list]
        unknown = sorted(set(angles) - set(names))
        if unknown:
            raise KeyError('not joints of {}: {}'.format(
                self.robot.name, ', '.join(unknown)))
        unmeasured = sorted(set(names) - set(angles) - self._received_joint_names)
        if unmeasured:
            raise ValueError(
                'never measured, so their angles are defaults, not poses: {}. '
                'Give them explicitly or wait for joint_states.'.format(
                    ', '.join(unmeasured)))
        av = np.array(self.robot.angle_vector(), dtype=np.float64)
        for name, angle in angles.items():
            av[names.index(name)] = angle
        return av

    def potentio_vector(self):
        """Returns current robot angle vector, This method uses caced data."""
        return self.robot.angle_vector()

    def send_ros_controller(
            self,
            action,
            joint_names,
            start_time,
            traj_points):
        """Send angle vector to ROS controller

        Parameters
        ----------
        TODO

        Returns
        -------
        TODO
        """
        joints = [getattr(self.robot, jn) for jn in joint_names]
        points = []
        for traj_point in traj_points:
            all_positions = traj_point[0]
            all_velocities = traj_point[1]
            duration = traj_point[2]
            positions = np.zeros(len(joint_names))
            velocities = np.zeros(len(joint_names))

            for i in range(len(joints)):
                joint = joints[i]
                idx = self.robot.angle_vector_index(joint)
                p = all_positions[idx]
                v = all_velocities[idx]
                positions[i] = p
                velocities[i] = v
            points.append((positions, velocities, duration))
        return self._send_follow_joint_trajectory(
            action, joint_names, start_time, points)

    def _send_follow_joint_trajectory(self, action, joint_names, start_time,
                                      points):
        """Send one FollowJointTrajectory goal to ``action``.

        Parameters
        ----------
        action : ControllerActionClient
            Action client of the controller.
        joint_names : list[str]
            Joints of the goal.
        start_time : float
            Delay [s] from now; the goal's header stamp.
        points : list[tuple]
            ``(positions, velocities, time_from_start)`` per point, the
            first two in ``joint_names`` order.

        Returns
        -------
        rclpy.task.Future
            Future of the goal request.
        """
        goal_msg = control_msgs.action.FollowJointTrajectory.Goal()
        goal_points = []
        if isinstance(start_time, Number):
            current_time = self.get_clock().now()
            start_duration = Duration(seconds=start_time)
            st = Time(nanoseconds=current_time.nanoseconds + start_duration.nanoseconds)

        goal_msg.trajectory.joint_names = list(joint_names)
        goal_msg.trajectory.header.stamp = st.to_msg()
        for positions, velocities, duration in points:
            goal_points.append(
                trajectory_msgs.msg.JointTrajectoryPoint(
                    positions=np.asarray(positions, dtype=np.float64).tolist(),
                    velocities=np.asarray(
                        velocities, dtype=np.float64).tolist(),
                    time_from_start=Duration(seconds=duration).to_msg()))
        goal_msg.trajectory.points = goal_points
        future = action.send_goal_async(goal_msg)

        # Store the future for wait_interpolation
        action._current_future = future

        # Set up callback to store goal handle when future completes
        def goal_response_callback(future):
            try:
                goal_handle = future.result()
                if goal_handle.accepted:
                    action._current_goal_handle = goal_handle
                else:
                    self.get_logger().warn("Goal was rejected")
            except Exception as e:
                self.get_logger().error(f"Error in goal response: {e}")

        future.add_done_callback(goal_response_callback)
        return future

    def angle_vector_sequence(self,
                              avs,
                              times=None,
                              controller_type=None,
                              start_time=0.0,
                              time_scale=5.0):
        """Send sequence of joint angles to robot

        Send sequence of joint angle to robot, this method returns
        immediately, so use self.wait_interpolation to block until the motion
        stops.

        Parameters
        ----------
        avs : list or numpy.ndarray
            [av0, av1, ..., avn]
            sequence of joint angles
        times : list of float or float
            [list tm0 tm1 ... tmn]
            sequence of duration(float) from previous angle-vector
            to next goal [sec].
            if times is atom, then use
                (list (make-list (length avs) :initial-element times))
                for times
            if designated each tmn is faster than fastest speed,
                use fastest speed
            if tmn is nil, then it will use 1/time_scale of the fastest speed.
        controller_type : string
            controller method name
        start_time : float
            time to start moving
        time_scale : float
            if time is not specified,
            it will use 1/time_scale of the fastest speed.
            time_scale must be >=1. (default: 5.0)

        Returns
        -------
        avs : list of numpy.ndarray
            list of angle vector.
        """
        if controller_type is None:
            controller_type = self.controller_type

        if controller_type not in self.controller_table:
            self.get_logger().warn('controller_type: {} not found'.
                                   format(controller_type))
            return False

        if not isinstance(times, list):
            times = len(avs) * [times]

        prev_av = self.angle_vector()
        traj_points = []
        total_steps = len(avs)
        # time_from_start counts from the goal's header stamp, which is
        # already start_time ahead of now (send_ros_controller): the points
        # start from 0, or the motion would start 2 * start_time late.
        next_start_time = 0.0
        for i_step in range(total_steps):
            av = avs[i_step]
            fastest_time = self.angle_vector_duration(
                prev_av, av, controller_type,
                return_joint_names=True)
            time = times[i_step]
            time = self._check_time(time, fastest_time, time_scale=time_scale)

            vel = np.zeros_like(prev_av)
            if i_step != total_steps - 1:
                next_time = times[i_step + 1]
                next_av = avs[i_step + 1]
                fastest_next_time = self.angle_vector_duration(
                    av, next_av, controller_type,
                    return_joint_names=True)
                next_time = self._check_time(
                    next_time, fastest_next_time, time_scale=time_scale)
                if time > 0.0 and next_time > 0.0:
                    v0 = self.sub_angle_vector(av, prev_av)
                    v1 = self.sub_angle_vector(next_av, av)
                    indices = v0 * v1 >= 0.0
                    vel[indices] = 0.5 * ((1.0 / time) * v0[indices]
                                          + (1.0 / next_time) * v1[indices])
            traj_points.append((av, vel, time + next_start_time))
            next_start_time += time
            prev_av = av

        cacts = self.controller_table[controller_type]
        controller_params = self.controller_param_table[controller_type]
        for action, controller_param in zip(cacts, controller_params):
            self.send_ros_controller(
                action,
                controller_param['joint_names'],
                start_time,
                traj_points)
        return avs

    def wait_interpolation(self, controller_type=None, timeout=0,
                           wait_for_state_update=True,
                           state_update_timeout=1.0):
        """Wait until last sent motion is finished.

        Parameters
        ----------
        controller_type : None or string
            controller to be wait
        timeout : float
            max time of for waiting
        wait_for_state_update : bool
            If True (default), after each action result arrives, also wait
            until a joint_state with stamp newer than the result time is
            received. This guarantees that an immediate ``update_robot_state``
            / ``self.robot.angle_vector()`` afterwards sees the post-motion
            state instead of a frame from before completion. Set to False to
            preserve the old "return as soon as the action result arrives"
            behaviour.
        state_update_timeout : float
            Seconds to wait for the post-motion joint_state. Bounded so a
            stalled state publisher cannot make wait_interpolation hang.

        Returns
        -------
        list[bool]
            return values are a list of is_interpolating for all controllers.
        """
        if controller_type:
            controller_actions = self.controller_table[controller_type]
        else:
            controller_actions = self.controller_table[self.controller_type]

        results = []
        start_time = time.time()

        for action in controller_actions:
            action_completed = False

            # First, wait for goal to be accepted
            if hasattr(action, '_current_future') and action._current_future:
                self.get_logger().info("Waiting for goal to be accepted...")

                # Wait for goal acceptance
                while not action._current_future.done():
                    time.sleep(0.01)
                    # After Ctrl-C the executor stops, so the future never
                    # completes; stop waiting instead of hanging the thread.
                    if not self.context.ok():
                        logger.warning(
                            "ROS context shut down while waiting for goal "
                            "acceptance")
                        results.append(True)
                        action_completed = True
                        break
                    if timeout > 0 and (time.time() - start_time) > timeout:
                        self.get_logger().warn(f"Goal acceptance timed out after {timeout}s")
                        results.append(True)
                        action_completed = True
                        break

                if action_completed:
                    continue

                # Check if goal was accepted
                try:
                    goal_handle = action._current_future.result()
                    if not goal_handle.accepted:
                        self.get_logger().warn("Goal was rejected")
                        results.append(False)
                        continue
                except Exception as e:
                    self.get_logger().error(f"Error getting goal handle: {e}")
                    results.append(False)
                    continue

            # Now wait for result
            result_future = action.get_result_async()
            if result_future is None:
                self.get_logger().info("No active goal to wait for")
                results.append(False)
                continue

            self.get_logger().info("Waiting for motion to complete...")

            # Wait for the motion to complete
            while not result_future.done():
                time.sleep(0.01)  # 10ms polling

                if not self.context.ok():
                    logger.warning(
                        "ROS context shut down while waiting for motion")
                    results.append(True)  # Still interpolating
                    action_completed = True
                    break

                # Check timeout
                if timeout > 0 and (time.time() - start_time) > timeout:
                    self.get_logger().warn(f"wait_interpolation timed out after {timeout}s")
                    results.append(True)  # Still interpolating
                    action_completed = True
                    break

            if not action_completed:
                # Future completed normally
                try:
                    result_future.result()
                    self.get_logger().info("Motion completed successfully")
                    results.append(False)  # Not interpolating anymore
                except Exception as e:
                    self.get_logger().error(f"Error getting result: {e}")
                    results.append(False)

        # After every controller has reported its goal result, optionally wait
        # for a fresh joint_state so that callers immediately seeing the post-
        # motion model state via update_robot_state() do not get a sample from
        # before the action result arrived (action result completes ~1 cycle
        # before joint_state_broadcaster publishes the final state).
        if wait_for_state_update:
            now = self.get_clock().now()
            self.wait_until_update_all_joints(
                now, timeout=state_update_timeout)

        return results

    def is_interpolating(self, controller_type=None):
        if controller_type:
            controller_actions = self.controller_table[controller_type]
        else:
            controller_actions = self.controller_table[self.controller_type]
        is_interpolatings = map(
            lambda action: action.is_interpolating(), controller_actions)
        return any(list(is_interpolatings))

    def is_moving(self, controller_type=None):
        """"Check whether the robot is moving due to follow_joint_trajectory.

        This is not limited to goals sent from the same instance.
        """
        if controller_type is None or controller_type == self.controller_type:
            is_movings = list(self.moving_status.values())
        else:
            is_movings = [self.moving_status[controller_type]]
        return any(is_movings)

    def angle_vector_duration(self, start_av, end_av, controller_type=None,
                              return_joint_names=False):
        """Calculate maximum time to reach goal for all joint.

        Parameters
        ----------
        start_av : list or np.ndarray
            start angle-vector
        end_av : list or np.ndarray
            end angle-vector (target position)
        controller_type : None or string
            type of controller
        return_joint_names : bool
            if True, return list of tuple (time, joint_name)

        Returns
        -------
        av_duration : float or list of tuple
            if return_joint_names is False,
                return max time of angle vector.
            if return_joint_names is True,
                return list of tuple (time, joint_name)
                where time is the time to reach goal for each joint
                and joint_name is the name of the joint at the same
        """
        if controller_type is None:
            controller_type = self.controller_type
        unordered_joint_names = set(
            _flatten([c['joint_names']
                      for c in self.controller_param_table[controller_type]]))
        joint_list = self.robot.joint_list
        diff_avs = self.sub_angle_vector(end_av, start_av)
        time_list = []
        for joint in joint_list:
            # A controller commands single-DoF joints only.
            if joint.name in unordered_joint_names \
                    and joint.joint_dof == 1:
                diff_angle = diff_avs[self.robot.angle_vector_index(joint)]
                if (isinstance(joint, RotationalJoint)
                    and abs(diff_angle) < 0.0017453292519943296) \
                    or (isinstance(joint, LinearJoint)
                        and abs(diff_angle) < 0.01):
                    time = 0
                else:
                    time = 1. * abs(diff_angle) / joint.max_joint_velocity
            else:
                time = 0
            if return_joint_names:
                time_list.append((time, joint.name))
            else:
                time_list.append(time)
        if return_joint_names:
            return time_list
        return max(time_list)

    def cancel_angle_vector(self, controller_type=None):
        """Stop motion via follow joint trajectory cancel

        Parameters
        ----------
        controller_type : str, optional
            Controller type to cancel. If None, cancels all controllers.
        """
        if controller_type is None:
            # Cancel all controllers
            for controller_type_key in self.controller_table:
                for action in self.controller_table[controller_type_key]:
                    action.cancel_all_goals()
        else:
            # Cancel specific controller
            if controller_type in self.controller_table:
                for action in self.controller_table[controller_type]:
                    action.cancel_all_goals()
            else:
                self.get_logger().warn(
                    f'Controller type {controller_type} not found for cancellation')


class ControllerActionClient:

    def __init__(self, node, ns, ActionSpec):
        self.node = node
        self.time_to_finish = 0
        self.last_feedback_msg_stamp = node.get_clock().now()
        self._action_client = ActionClient(node, ActionSpec, ns)
        self._current_goal_handle = None

    def wait_for_server(self, timeout_sec=None):
        return self._action_client.wait_for_server(timeout_sec=timeout_sec)

    def send_goal_async(self, goal):
        future = self._action_client.send_goal_async(goal)
        return future

    def send_goal(self, goal):
        future = self.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.node, future)
        self._current_goal_handle = future.result()
        return self._current_goal_handle

    def get_result_async(self):
        if self._current_goal_handle:
            return self._current_goal_handle.get_result_async()
        return None

    def cancel_all_goals(self):
        # Cancel current goal if it exists
        if self._current_goal_handle:
            return self._current_goal_handle.cancel_goal_async()
        else:
            # No active goal to cancel
            self.node.get_logger().info("No active goal to cancel")
            return None

    def is_interpolating(self):
        if self._current_goal_handle:
            return not self._current_goal_handle.accepted
        return False

import copy
import datetime
from functools import partial
from functools import reduce
from logging import getLogger
from numbers import Number
import sys

import actionlib
import actionlib_msgs.msg
import control_msgs.msg
import numpy as np
import rospy
from sensor_msgs.msg import JointState
import trajectory_msgs.msg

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


class ROSRobotInterfaceBase(object):

    """ROSRobotInterface is a class for interacting with a real robot.

    ROSRobotInterface is a class for interacting with a real robot through
    JointTrajectoryAction servers and JointState topics.

    """

    def __init__(self, robot,
                 default_controller='default_controller',
                 joint_states_topic='joint_states',
                 joint_states_queue_size=1,
                 controller_timeout=3,
                 namespace=None):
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

        """
        if rospy.rostime._rostime_initialized is False:
            rospy.init_node('robot_interface',
                            anonymous=True,
                            disable_signals=True)

        wait_seconds = 180
        start_time = datetime.datetime.now()
        ros_current_time = rospy.Time.now()
        if rospy.get_param('use_sim_time', False) \
                and ros_current_time.to_sec() == 0 \
                and ros_current_time.to_nsec() == 0:
            rospy.logdebug(
                '[{}] /use_sim_time is TRUE, check if /clock is published'.
                format(rospy.get_name()))
            while (ros_current_time.to_sec() == 0
                   and ros_current_time.to_nsec() == 0):
                diff_time = datetime.datetime.now() - start_time
                if diff_time.seconds > wait_seconds:
                    rospy.logfatal(
                        '[{}] /use_sim_time is TRUE '
                        'but /clock is NOT PUBLISHED'.format(rospy.get_name()))
                    rospy.logfatal('[{}] {} seconds elapsed. aborting...'.
                                   format(rospy.get_name(), wait_seconds))
                    sys.exit(1)
                rospy.logwarn(
                    '[{}] waiting /clock... {} seconds elapsed.'.
                    format(rospy.get_name(),
                           diff_time.seconds + 1e-6 * diff_time.microseconds))
                ros_current_time = rospy.Time.now()
            rospy.loginfo('[{}] /clock is now published.'
                          .format(rospy.get_name()))

        self.robot = copy.deepcopy(robot)
        self.robot_state = dict()
        self.moving_status = dict()
        self.prev_moving_status = dict()
        self.controller_timeout = controller_timeout
        self.joint_action_enable = True
        self.namespace = namespace
        self._joint_state_msg = None
        self._received_joint_names = set()
        if self.namespace:
            self.joint_states_topic = '{}/{}'.format(
                self.namespace, joint_states_topic)
        else:
            self.joint_states_topic = joint_states_topic
        self.joint_states_sub = rospy.Subscriber(
            self.joint_states_topic, JointState,
            callback=self.joint_state_callback,
            queue_size=joint_states_queue_size)

        self.controller_table = {}
        self.controller_param_table = {}
        self.controller_type = default_controller
        self.controller_actions = self.add_controller(
            self.controller_type, create_actions=True, joint_enable_check=True)
        self._additional_joint_states_subs = []

    def add_joint_states_topic(self, topic_name, queue_size=1):
        """Subscribe to an additional joint_states topic.

        This allows combining joint states from multiple topics
        (e.g., when controlling multiple robots or robot parts).

        Parameters
        ----------
        topic_name : str
            The topic name to subscribe to.
        queue_size : int
            Queue size for the subscriber. Default is 1.

        Returns
        -------
        subscriber : rospy.Subscriber
            The created subscriber.
        """
        sub = rospy.Subscriber(
            topic_name, JointState,
            callback=self.joint_state_callback,
            queue_size=queue_size)
        self._additional_joint_states_subs.append(sub)
        rospy.loginfo(
            "Added additional joint_states topic: {}".format(topic_name))
        return sub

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
                    rospy.logwarn(
                        'Time has been changed from {} to {} '.format(
                            org_time, time)
                        + 'due to joint velocity limit. '
                        + 'Make sure that joint limit is correctly set in urdf'
                        + ' and the following joints had requested times'
                        + ' shorter than the minimum allowed: {}'.format(
                            joints_violating_minimum_time))
                return time
            if time < fastest_time:
                rospy.logwarn(
                    'Time has been changed from {} to {} '
                    'due to joint velocity limit. '
                    'Make sure that joint limit is correctly set in urdf'.
                    format(time, fastest_time))
                time = fastest_time
        elif time is None:
            if isinstance(fastest_time, list) and len(fastest_time) > 0:
                fastest_time = max([t for t, _ in fastest_time])
            time = time_scale * fastest_time
            rospy.logwarn(
                'Time of send angle vector is set to {}. '
                'If the speed seems slow, check if '
                'joint velocity limit is correctly set in urdf'.
                format(time))
        else:
            raise ValueError(
                'time is invalid type. {}'.format(time))
        return time

    def wait_until_update_all_joints(self, tgt_tm, timeout=3.0):
        """Wait until all joints have been updated.

        Only joints that have been received from joint_states topics are
        checked. Joints that are not published in any topic are ignored.

        Parameters
        ----------
        tgt_tm : rospy.Time or bool
            Target time to compare against joint update timestamps.
        timeout : float
            Maximum time to wait in seconds. Default is 3.0.
        """
        self._not_updated_joints = []
        self._timeout_reason = "wait_until_update_all_joints did not complete"
        if isinstance(tgt_tm, rospy.Time):
            initial_time = tgt_tm.to_nsec()
        else:
            initial_time = rospy.Time.now().to_nsec()
        start_wait = rospy.get_time()
        while not rospy.is_shutdown():
            if 'stamp_list' in self.robot_state and self._received_joint_names:
                model_names = self.robot_state['name']
                stamps = self.robot_state['stamp_list']
                # Only check joints that exist in subscribed topics
                check_results = []
                for i, name in enumerate(model_names):
                    if name in self._received_joint_names:
                        ts = stamps[i]
                        check_results.append(
                            ts is not None and ts.to_nsec() > initial_time)
                if check_results and all(check_results):
                    return True
            if (rospy.get_time() - start_wait) > timeout:
                self._set_timeout_reason(initial_time)
                rospy.logwarn(
                    "wait_until_update_all_joints timeout. "
                    "{}".format(self._timeout_reason))
                return False
            rospy.sleep(0.01)
        self._timeout_reason = "rospy is shutdown"
        return False

    def _set_timeout_reason(self, initial_time):
        """Set the timeout reason based on robot_state."""
        if 'stamp_list' not in self.robot_state \
           or 'name' not in self.robot_state:
            self._timeout_reason = \
                "No joint_states message received. " \
                "robot_state keys: {}".format(list(self.robot_state.keys()))
        else:
            stamp_list = self.robot_state['stamp_list']
            joint_names = self.robot_state['name']
            if len(joint_names) == 0 or len(stamp_list) == 0:
                self._timeout_reason = \
                    "joint_names or stamp_list is empty. " \
                    "len(joint_names): {}, len(stamp_list): {}".format(
                        len(joint_names), len(stamp_list))
                return
            for name, ts in zip(joint_names, stamp_list):
                if ts is None or ts.to_nsec() <= initial_time:
                    self._not_updated_joints.append(name)
            if self._not_updated_joints:
                self._timeout_reason = \
                    "Not updated joints: {}".format(self._not_updated_joints)
            else:
                self._timeout_reason = \
                    "All joints received but timestamps not newer than " \
                    "initial_time. Check /use_sim_time parameter."

    def set_robot_state(self, key, msg):
        self.robot_state[key] = msg

    def set_moving_status(self, key, msg):
        """Update the moving status based on follow_joint_trajectory.

        While the robot is moving, the latest goal status is ACTIVE (1).
        When the goal is achieved, its status changes to SUCCEEDED (3).
        """
        moving = any(
            goal_status.status in (actionlib_msgs.msg.GoalStatus.ACTIVE,
                                   actionlib_msgs.msg.GoalStatus.PREEMPTING)
            for goal_status in msg.status_list
        )
        if moving:
            self.moving_status[key] = True
            self.prev_moving_status[key] = True
        elif self.prev_moving_status.get(key, False):
            # If all goals are completed, the status stays True
            # for one more cycle in case a new goal is added immediately.
            self.moving_status[key] = True
            self.prev_moving_status[key] = False
        else:
            self.moving_status[key] = False

    def update_robot_state(self, wait_until_update=False):
        """Update robot state.

        Parameters
        ----------
        wait_until_update : bool
            if True TODO

        Returns
        -------
        TODO
        """
        if wait_until_update:
            if not self.wait_until_update_all_joints(wait_until_update):
                return False
        if not self.robot_state:
            self._timeout_reason = \
                "robot_state is empty (no joint_states callback received)"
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
        self._received_joint_names.update(msg.name)
        if 'name' in self.robot_state:
            robot_state_names = self.robot_state['name']
        else:
            # Initialize with all joint names from the robot model
            robot_state_names = [j.name for j in self.robot.joint_list]
            self.robot_state['name'] = robot_state_names
            for key in ['position', 'velocity', 'effort']:
                self.robot_state[key] = np.zeros(len(robot_state_names))
            self.robot_state['stamp_list'] = [None for _ in robot_state_names]

        # set joint data
        joint_names = msg.name
        stamp_list = self.robot_state['stamp_list']
        for key in ['position', 'velocity', 'effort']:
            joint_data = getattr(msg, key)
            index = 0
            if len(joint_names) == len(joint_data):
                data = self.robot_state[key]
                for jn in joint_names:
                    # Skip joint names that are not in the robot model
                    if jn not in robot_state_names:
                        index += 1
                        continue
                    joint_index = robot_state_names.index(jn)
                    data[joint_index] = joint_data[index]
                    index += 1

                    # update stamp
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
                if self.namespace is not None \
                   and not controller_action.startswith('/'):
                    controller_action = '{}/{}'.format(
                        self.namespace,
                        controller_action)
                action = ControllerActionClient(self,
                                                controller_action,
                                                controller['action_type'])
                tmp_actions.append(action)
                tmp_actions_name.append(controller_action)
                if 'controller_type' in controller:
                    controller_type_actions[
                        controller['controller_type']] = [action]
                    controller_type_params[
                        controller['controller_type']] = [controller]
            for action, action_name in zip(tmp_actions, tmp_actions_name):
                if self.controller_timeout is None:
                    rospy.logwarn(
                        'Waiting for actionlib interface forever '
                        'because controller-timeout is None')
                rospy.loginfo('Waiting for actionlib interface {}'
                              .format(action_name))
                if not (
                    self.joint_action_enable and action.wait_for_server(
                        rospy.Duration(
                            self.controller_timeout))):
                    rospy.logwarn('{} is not respond, {}_interface is disable'.
                                  format(action, self.robot.name))
                    rospy.logwarn('make sure that you can run '
                                  "'rostopic echo {0}/status' "
                                  "and 'rostopic info {0}/status'".
                                  format(action_name))
                    if joint_enable_check:
                        self.joint_action_enable = False
                        return []
                else:
                    rospy.loginfo('Actionlib interface {} is enabled'
                                  .format(action_name))
            for param in self.default_controller():
                controller_state = param['controller_state']
                trajectory_status = '{}/status'.format(
                    param['controller_action'])
                if self.namespace is not None \
                   and not controller_state.startswith('/'):
                    controller_state_topic_name = '{}/{}'.format(
                        self.namespace,
                        controller_state)
                else:
                    controller_state_topic_name = controller_state
                if self.namespace is not None \
                   and not trajectory_status.startswith('/'):
                    trajectory_status_topic_name = '{}/{}'.format(
                        self.namespace,
                        trajectory_status)
                else:
                    trajectory_status_topic_name = trajectory_status
                # Bind the key of this controller now. A bare closure reads
                # the loop variable when a message arrives, so every
                # subscriber would store under the last controller's key.
                rospy.Subscriber(
                    controller_state_topic_name,
                    control_msgs.msg.JointTrajectoryControllerState,
                    partial(self.set_robot_state, controller_state))
                rospy.Subscriber(
                    trajectory_status_topic_name,
                    actionlib_msgs.msg.GoalStatusArray,
                    partial(self.set_moving_status, param['controller_type']))
        else:  # not creating actions, just search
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
            'follow_joint_trajectory_action',
            controller_state='fullbody_controller/state',
            action_type=control_msgs.msg.FollowJointTrajectoryAction,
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
                     velocities=None,
                     interpolation=None,
                     interpolation_dt=0.01):
        """Send joint angle to robot

        Send joint angle to robot. this method returns immediately, so use
        self.wait_interpolation to block until the motion stops.

        Parameters
        ----------
        av : list or numpy.ndarray
            joint angle vector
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
        velocities : numpy.ndarray or None
            velocities at goal position
        interpolation : str or None
            interpolation method. 'linear' or 'minjerk'.
            If None, send single trajectory point (default behavior).
            If specified, interpolate trajectory and send via
            angle_vector_sequence.
        interpolation_dt : float
            time step for interpolation in [sec]. (default: 0.01)

        Returns
        -------
        av : np.ndarray
            angle-vector of real robots
        """
        if av is None:
            if not self.update_robot_state(wait_until_update=True):
                reason = getattr(self, '_timeout_reason', 'Unknown reason')
                raise RuntimeError(
                    "Failed to get joint states from topic '{}': "
                    "joint state update timed out. {}".format(
                        self.joint_states_topic, reason))
            return self.robot.angle_vector()
        if controller_type is None:
            controller_type = self.controller_type
        if controller_type not in self.controller_table:
            rospy.logwarn(
                'controller_type {} not found'.format(controller_type))
            return False

        # check and decide time
        fastest_time = self.angle_vector_duration(
            self.angle_vector(),
            av,
            controller_type,
            return_joint_names=True)
        time = self._check_time(time, fastest_time, time_scale=time_scale)

        # Use interpolation if specified
        if interpolation is not None:
            return self._angle_vector_with_interpolation(
                av, time, controller_type, start_time,
                interpolation, interpolation_dt)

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

    def _angle_vector_with_interpolation(
            self, av, time, controller_type, start_time,
            interpolation, interpolation_dt):
        """Send angle vector using interpolation method.

        Parameters
        ----------
        av : numpy.ndarray
            target joint angle vector
        time : float
            time to goal in [sec]
        controller_type : string
            controller method name
        start_time : float
            time to start moving
        interpolation : str
            interpolation method. 'linear' or 'minjerk'.
        interpolation_dt : float
            time step for interpolation in [sec].

        Returns
        -------
        av : np.ndarray
            angle-vector
        """
        if interpolation not in ('linear', 'minjerk'):
            raise ValueError(
                "Unknown interpolation method: {}. "
                "Use 'linear' or 'minjerk'.".format(interpolation))

        current_av = self.robot.angle_vector()

        # Generate time samples (excluding t=0)
        n_steps = max(1, int(time / interpolation_dt))
        t_samples = np.linspace(interpolation_dt, time, n_steps)

        if interpolation == 'linear':
            # Linear interpolation
            alpha = t_samples / time
            positions = (1 - alpha[:, np.newaxis]) * current_av \
                + alpha[:, np.newaxis] * av
        else:
            # Minimum jerk interpolation (5th order polynomial)
            # With zero velocity and acceleration at boundaries
            tau = t_samples / time
            # s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            positions = (1 - s[:, np.newaxis]) * current_av \
                + s[:, np.newaxis] * av

        avs = [positions[i] for i in range(len(positions))]
        tms = [interpolation_dt] * len(avs)

        return self.angle_vector_sequence(
            avs, tms, controller_type, start_time, time_scale=1.0)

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
        goal = action.action_client.ActionGoal()
        goal_points = []
        if isinstance(start_time, Number):
            st = rospy.Time.now() + rospy.Duration(start_time)
        joints = [getattr(self.robot, jn) for jn in joint_names]

        goal.header.seq = 1
        goal.header.stamp = st

        if isinstance(goal, control_msgs.msg.SingleJointPositionActionGoal):
            raise NotImplementedError
        else:
            goal.goal.trajectory.joint_names = joint_names
            goal.goal.trajectory.header.stamp = st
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
                goal_points.append(
                    trajectory_msgs.msg.JointTrajectoryPoint(
                        positions=positions,
                        velocities=velocities,
                        time_from_start=rospy.Duration(duration)))
            goal.goal.trajectory.points = goal_points
        return action.send_goal(goal.goal)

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
                (list (make-list (length avs) :initial-element times)))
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
            # use default self.controller_type if controller_type is None
            controller_type = self.controller_type

        if controller_type not in self.controller_table:
            rospy.logwarn('controller_type: {} not found'.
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

    def wait_interpolation(self, controller_type=None, timeout=0):
        """Wait until last sent motion is finished.

        Parameters
        ----------
        controller_type : None or string
            controller to be wait
        timeout : float
            max time of for waiting

        Returns
        -------
        list[bool]
            return values are a list of is_interpolating for all controllers.
        """
        if controller_type:
            controller_actions = self.controller_table[controller_type]
        else:
            controller_actions = self.controller_table[self.controller_type]
        for action in controller_actions:
            # TODO(simultaneously wait_for_result)
            action.wait_for_result(timeout=rospy.Duration(timeout))
        is_interpolatings = map(
            lambda action: action.is_interpolating(), controller_actions)
        return list(is_interpolatings)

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

    def cancel_angle_vector(self):
        """Stop motion via follow joint trajectory cancel

        """
        for action in self.controller_actions:
            action.cancel_all_goals()


class ControllerActionClient(actionlib.SimpleActionClient):

    def __init__(self, robot_interface, ns, ActionSpec):
        self.ri = robot_interface
        self.time_to_finish = 0
        self.last_feedback_msg_stamp = rospy.Time.now()
        actionlib.SimpleActionClient.__init__(self, ns, ActionSpec)

    def action_feedback_cb(self, msg):
        rospy.logdebug('action_feedback_cb {}'.format(msg))
        self.last_feedback_msg_stamp = msg.header.stamp

    def is_interpolating(self):
        return not self.simple_state == actionlib.SimpleGoalState.DONE

"""Plan and execute one joint-space goal through MoveIt's MoveGroup action.

Exits 0 only if move_group reports success and /joint_states then shows
every goal joint within tolerance of its target -- i.e. the trajectory
really ran on the controllers Gazebo drives, not just in the planner.

Usage: ``python3 plan_once.py --group limb_1 shoulder=0.5 elbow=0.3``
(run with a sourced ROS 2 environment providing rclpy and moveit_msgs).
"""

import argparse
import sys
import time

from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints
from moveit_msgs.msg import JointConstraint
from moveit_msgs.msg import MoveItErrorCodes
import rclpy
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, help="planning group")
    parser.add_argument("--action", default="/move_action", help="MoveGroup action name")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds for each of: server, result, reaching the goal")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="allowed |position - target| in /joint_states [rad]")
    parser.add_argument("targets", nargs="+", metavar="JOINT=POSITION")
    args = parser.parse_args()
    targets = {}
    for item in args.targets:
        name, sep, value = item.partition("=")
        if not sep:
            parser.error("target {!r} is not JOINT=POSITION".format(item))
        targets[name] = float(value)
    return args, targets


def spin_until(node, done, timeout):
    """Spin ``node`` until ``done()`` is true; False on timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if done():
            return True
        rclpy.spin_once(node, timeout_sec=0.1)
    return done()


def main():
    args, targets = parse_args()
    rclpy.init()
    node = rclpy.create_node("gz_smoke_plan_once")
    latest = {}
    node.create_subscription(
        JointState, "/joint_states",
        lambda msg: latest.update(zip(msg.name, msg.position)), 10)

    client = ActionClient(node, MoveGroup, args.action)
    if not client.wait_for_server(timeout_sec=args.timeout):
        sys.exit("no {} action server within {} s".format(args.action, args.timeout))

    goal = MoveGroup.Goal()
    goal.request.group_name = args.group
    goal.request.num_planning_attempts = 1
    goal.request.allowed_planning_time = 5.0
    goal.request.max_velocity_scaling_factor = 0.5
    goal.request.max_acceleration_scaling_factor = 0.5
    goal.request.start_state.is_diff = True
    goal.request.goal_constraints.append(Constraints(joint_constraints=[
        JointConstraint(joint_name=name, position=position,
                        tolerance_above=0.01, tolerance_below=0.01, weight=1.0)
        for name, position in targets.items()]))
    goal.planning_options.plan_only = False

    send = client.send_goal_async(goal)
    if not spin_until(node, send.done, args.timeout) or not send.result().accepted:
        sys.exit("MoveGroup goal was not accepted")
    result = send.result().get_result_async()
    if not spin_until(node, result.done, args.timeout):
        sys.exit("no MoveGroup result within {} s".format(args.timeout))
    code = result.result().result.error_code.val
    if code != MoveItErrorCodes.SUCCESS:
        sys.exit("MoveGroup failed with error code {}".format(code))

    def reached():
        return all(name in latest and abs(latest[name] - target) <= args.tolerance
                   for name, target in targets.items())

    if not spin_until(node, reached, args.timeout):
        sys.exit("joint_states {} did not reach {}".format(
            {name: latest.get(name) for name in targets}, targets))
    print("planned and executed: joint_states {}".format(
        {name: round(latest[name], 3) for name in targets}))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

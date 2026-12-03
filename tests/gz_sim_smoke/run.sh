#!/usr/bin/env bash
# Smoke test: generate a package with skrobot's gz sim generators, build it
# with colcon, launch each of its gz sim launch files with a headless Gazebo
# server, and require the controllers to come up active and /joint_states to
# publish.  For gazebo_moveit.launch.py, move_group must also come up and
# plan and execute one joint-space goal on the Gazebo-driven controllers.
# For gz_sim_xacro.launch.py, its IMU must reach ROS through the bridge,
# reading gravity, and its contact sensor's topic must exist in Gazebo.
# Before any launch, skrobot's predicted Gazebo collision names are
# compared with `gz sdf -p`.
#
# Usage: tests/gz_sim_smoke/run.sh
# Environment:
#   ROS_DISTRO_NAME  ROS 2 distribution under /opt/ros (default: jazzy)
#   SKROBOT_PYTHON   interpreter that can import skrobot (default: python3)
#   GZ_SMOKE_TIMEOUT seconds to wait for the controllers (default: 180)
#   GZ_SMOKE_WORKDIR workspace directory (default: a fresh mktemp -d)
set -eo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
distro=${ROS_DISTRO_NAME:-jazzy}
python=${SKROBOT_PYTHON:-python3}
timeout_s=${GZ_SMOKE_TIMEOUT:-180}
ws=${GZ_SMOKE_WORKDIR:-$(mktemp -d)}
package=gz_smoke
controllers=(joint_state_broadcaster all_joints_controller)
launch_files=(gazebo.launch.py gz_sim_xacro.launch.py gazebo_moveit.launch.py)
# The planning group build_moveit_package derives from gz_smoke.urdf, and a
# goal inside the joint limits of gz_smoke.urdf.
moveit_group=limb_1
moveit_goal=(shoulder=0.5 elbow=0.4)

echo "workspace: $ws"
mkdir -p "$ws/src"
rm -rf "${ws:?}/src/$package"
# Generated before ROS is sourced, so the ROS environment cannot shadow the
# interpreter's own packages.
$python "$here/make_package.py" "$ws/src/$package"

# setup.bash reads unset variables, so it must not run under `set -u`.
# shellcheck disable=SC1090
source "/opt/ros/$distro/setup.bash"
colcon --log-base "$ws/log" build --base-paths "$ws/src" --build-base "$ws/build" \
  --install-base "$ws/install" --event-handlers console_direct-
# shellcheck disable=SC1091
source "$ws/install/setup.bash"

echo "::group::collision names: skrobot vs gz sdf -p"
python3 "$here/check_collision_names.py" "$ws/src/$package/collision_names" || {
  echo "::error::FAIL: gz_collision_names does not match Gazebo's URDF conversion"
  exit 1
}
echo "::endgroup::"

# Keep this run's ROS graph and Gazebo transport to itself, so a developer
# machine with other nodes or simulators running does not interfere.
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( (RANDOM % 100) + 100 ))}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION="gz_smoke_$$"

launch_pid=""
stop_launch() {
  if [ -n "$launch_pid" ] && kill -0 "$launch_pid" 2>/dev/null; then
    # ros2 launch shuts its children down on SIGINT; the whole process group
    # (started as a job of its own) is killed if that does not finish.
    kill -INT -- "-$launch_pid" 2>/dev/null || true
    for _ in $(seq 20); do
      kill -0 "$launch_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$launch_pid" 2>/dev/null || true
  fi
  launch_pid=""
}
trap stop_launch EXIT

controllers_active() {
  local listing
  # strip the colour codes ros2control's CLI puts around the state
  listing=$(timeout 15 ros2 control list_controllers 2>/dev/null \
    | sed 's/\x1b\[[0-9;]*m//g') || return 1
  for c in "${controllers[@]}"; do
    grep -Eq "^${c}[[:space:]].*[[:space:]]active([[:space:]]|$)" <<<"$listing" || return 1
  done
  echo "$listing"
}

# The forearm IMU of gz_sim_xacro.launch.py, held still by its controller:
# its message must arrive on the ROS side with the frame link as frame_id
# and an acceleration of about g.
# --no-lost-messages: otherwise `ros2 topic echo` prints a "A message was
# lost!!!" notice to stdout ahead of the message whenever the subscription
# drops one, and that notice is what the parser below would read.
imu_reads_gravity() {
  timeout 30 ros2 topic echo --once --no-lost-messages /forearm_imu \
    sensor_msgs/msg/Imu 2>/dev/null \
    | python3 -c '
import math, sys, yaml
msg = yaml.safe_load(sys.stdin.read().split("---")[0])
a = msg["linear_acceleration"]
norm = math.sqrt(a["x"] ** 2 + a["y"] ** 2 + a["z"] ** 2)
print("/forearm_imu frame_id={} |a|={:.3f}".format(msg["header"]["frame_id"], norm))
sys.exit(0 if msg["header"]["frame_id"] == "forearm_imu_frame" and abs(norm - 9.8) < 0.5 else 1)
'
}

move_group_ready() {
  timeout 15 ros2 action list 2>/dev/null | grep -qx /move_action
}

status=0
for launch_file in "${launch_files[@]}"; do
  log="$ws/${launch_file%.launch.py}.log"
  echo "::group::ros2 launch $package $launch_file gui:=false (log: $log)"
  # Job control on for this one job, so it gets a process group of its own
  # whose id is its pid (setsid would fork, and $! would not be the leader,
  # whenever the caller already runs it as a group leader).
  set -m
  ros2 launch "$package" "$launch_file" gui:=false rviz:=false >"$log" 2>&1 &
  launch_pid=$!
  set +m

  deadline=$(( SECONDS + timeout_s ))
  ok=false
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ! kill -0 "$launch_pid" 2>/dev/null; then
      echo "ros2 launch exited before the controllers came up"
      break
    fi
    if controllers_active; then
      if [ "$launch_file" != gazebo_moveit.launch.py ] || move_group_ready; then
        ok=true
        break
      fi
    fi
    sleep 3
  done
  if ! $ok && [ "$SECONDS" -ge "$deadline" ]; then
    echo "controllers (and move_group, for MoveIt) not ready within ${timeout_s}s"
  fi

  if $ok && ! timeout 30 ros2 topic echo --once /joint_states sensor_msgs/msg/JointState >/dev/null; then
    echo "controllers are active but /joint_states did not publish"
    ok=false
  fi
  if $ok && [ "$launch_file" = gz_sim_xacro.launch.py ]; then
    if ! imu_reads_gravity; then
      echo "/forearm_imu did not reach ROS reading gravity from forearm_imu_frame"
      ok=false
    elif ! timeout 15 gz topic -l | grep -qx /forearm_contact; then
      echo "Gazebo has no /forearm_contact topic: the contact sensor was not created"
      ok=false
    fi
  fi
  if $ok && [ "$launch_file" = gazebo_moveit.launch.py ]; then
    echo "/move_action is up; planning and executing ${moveit_goal[*]}"
    if ! python3 "$here/plan_once.py" --group "$moveit_group" "${moveit_goal[@]}"; then
      echo "MoveIt did not plan and execute the goal on the Gazebo controllers"
      ok=false
    fi
  fi
  stop_launch
  echo "::endgroup::"
  if $ok; then
    echo "PASS: $launch_file -- ${controllers[*]} active, /joint_states publishing$(
      [ "$launch_file" = gazebo_moveit.launch.py ] && echo ", MoveIt goal executed")$(
      [ "$launch_file" = gz_sim_xacro.launch.py ] && echo ", IMU and contact sensors up")"
  else
    echo "::error::FAIL: $launch_file -- see the messages above; launch log follows"
    cat "$log"
    status=1
  fi
done
exit $status

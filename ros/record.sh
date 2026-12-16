#!/usr/bin/env bash
# Run one controller in f1tenth_gym_ros on a hidden X display and record the RViz view.
#
#   ros/record.sh TRACK CONTROLLER VIEW LAPS OUT_BASENAME [extra node params...]
#   ros/record.sh gbr results/models/sac_residual_s1 overview 2 gbr_sac
#   ros/record.sh gbr pp chase 1 gbr_pp_chase -p start_s:=0.0
#
# Needs: ROS 2 Humble, a built f1tenth_gym_ros workspace (WS, default ~/f1tenth_ros_ws),
# Xvfb and ffmpeg. Writes results/ros/videos/OUT.mp4 and appends laps to results/ros/laps.csv.
set -euo pipefail
TRACK=$1; CTRL=$2; VIEW=$3; LAPS=$4; OUT=$5; shift 5
REPO=$(cd "$(dirname "$0")/.." && pwd)
WS=${WS:-$HOME/f1tenth_ros_ws}
PY=${PY:-$REPO/.venv/bin/python}
DISP=${DISP:-:99}
mkdir -p "$REPO/ros/out" "$REPO/results/ros/videos"

set +u; source /opt/ros/humble/setup.bash; source "$WS/install/setup.bash"; set -u
# the bridge imports f1tenth_gym (dev-humble) from the workspace venv; our node uses $PY explicitly
[ -f "$WS/.venv/bin/activate" ] && { set +u; source "$WS/.venv/bin/activate"; set -u; }
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}  # keep the sim off any other ROS graph on this machine
read -r MAP SX SY ST < <($PY "$REPO/ros/export_map.py" "$TRACK" "$REPO/ros/out/maps")
RVIZ="$REPO/ros/out/${TRACK}_${VIEW}.rviz"
$PY "$REPO/ros/make_rviz.py" "$TRACK" "$VIEW" "$RVIZ" >/dev/null

cleanup() { kill ${FF:-} ${LAUNCH:-} ${XV:-} 2>/dev/null || true; sleep 1; pkill -f "gym_bridge|map_server|rviz2|robot_state_publisher|lifecycle_manager" 2>/dev/null || true; }
trap cleanup EXIT

Xvfb "$DISP" -screen 0 1600x900x24 >/dev/null 2>&1 & XV=$!
sleep 1
export DISPLAY=$DISP
ros2 launch "$REPO/ros/sim_launch.py" map:="$MAP" sx:="$SX" sy:="$SY" stheta:="$ST" rviz:="$RVIZ" \
  >"$REPO/ros/out/${OUT}_launch.log" 2>&1 & LAUNCH=$!
sleep 8   # bridge, map server and RViz come up

ffmpeg -y -loglevel error -f x11grab -draw_mouse 0 -video_size 1600x900 -framerate 30 -i "$DISP" -vf crop=1550:730:25:71 \
  -c:v libx264 -preset veryfast -pix_fmt yuv420p -crf 23 "$REPO/results/ros/videos/$OUT.mp4" & FF=$!
nice -n 19 $PY "$REPO/ros/rl_drive_node.py" --ros-args -p track:="$TRACK" -p controller:="$CTRL" \
  -p laps:="$LAPS" -p log:="$REPO/results/ros/laps.csv" "$@"
sleep 2
kill -INT $FF; wait $FF 2>/dev/null || true
echo "video: results/ros/videos/$OUT.mp4"

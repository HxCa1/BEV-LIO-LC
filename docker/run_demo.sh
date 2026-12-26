#!/usr/bin/env bash
# Play the complete street_08 sequence into the BEV-LIO node and score the trajectory.
set -eo pipefail
DATA_DIR=${DATA_DIR:-/data}
OUT_DIR=${OUT_DIR:-/out}
RATE=${RATE:-0.5}
BEV_SCALE=${BEV_SCALE:-0.001}
LOOP=${LOOP:-false}
TIME_UNIT=${TIME_UNIT:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
BAG=$DATA_DIR/street_08_lidar_imu.bag
[ -f "$BAG" ] || { echo "[demo] $BAG is missing: run docker/fetch_data.py first"; exit 1; }
source /opt/ros/noetic/setup.bash
source /ws/devel/setup.bash
mkdir -p "$OUT_DIR"
POSES=$OUT_DIR/poses_tum.txt
rm -f "$POSES" "$OUT_DIR/path_corrected_tum.txt"

roscore > "$OUT_DIR/roscore.log" 2>&1 &
CORE=$!
for _ in $(seq 60); do rostopic list > /dev/null 2>&1 && break; sleep 1; done
python3 "$HERE/record_poses.py" "$OUT_DIR" "$LOOP" &
RECORDER=$!
roslaunch "$HERE/demo.launch" bev_scale:="$BEV_SCALE" time_unit:="$TIME_UNIT" loop:="$LOOP" > "$OUT_DIR/node.log" 2>&1 &
LAUNCH=$!
trap 'kill $LAUNCH $RECORDER $CORE 2> /dev/null || true' EXIT
echo "[demo] street_08 at ${RATE}x, bev_scale $BEV_SCALE, timestamp_unit $TIME_UNIT, loop closure $LOOP"
rosbag play --quiet --wait-for-subscribers -d 20 -r "$RATE" "$BAG" \
  --topics /velodyne_points /handsfree/imu < /dev/null &
PLAY=$!
stopped() {
  echo "[demo] the node has stopped; last lines of node.log:"
  tail -n 30 "$OUT_DIR/node.log"
  echo "[demo] RESULT: FAIL"
  kill $PLAY 2> /dev/null || true
  exit 1
}
sleep 10
while kill -0 $PLAY 2> /dev/null; do pgrep -x bevlio_mapping > /dev/null || stopped; sleep 5; done
# The node queues what it has not processed yet: wait until no pose has come for 20 s.
count=-1
while now=$(wc -l < "$POSES"); [ "$now" != "$count" ]; do count=$now; sleep 20; done
NODE=$(pgrep -x bevlio_mapping) || stopped
echo "[demo] peak memory of the node: $(awk '/VmHWM/ {printf "%.1f GB", $2 / 1e6}' "/proc/$NODE/status")"
kill -INT $LAUNCH $RECORDER
wait $LAUNCH $RECORDER || true
grep -c "icp  success" "$OUT_DIR/node.log" | sed 's/^/[demo] accepted loop closures: /' || true
python3 "$HERE/evaluate.py" "$DATA_DIR/street_08_gt.txt" "$OUT_DIR" | tee "$OUT_DIR/scores.txt"

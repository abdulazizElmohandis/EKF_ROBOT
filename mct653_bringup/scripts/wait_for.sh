#!/bin/bash
# roslaunch launch-prefix that delays a node until its inputs exist:
#
#   launch-prefix="$(find mct653_bringup)/scripts/wait_for.sh"                 -> waits for /clock
#   launch-prefix="$(find mct653_bringup)/scripts/wait_for.sh /a /b --"        -> waits for /clock, /a, /b
#
# Each topic must have published at least one message; then the script replaces
# itself (exec) with the node command that roslaunch appends. This removes
# start-up race warnings (e.g. rosbag record: "use_sim_time set to true and no
# clock published") without hiding any warning that occurs during a run.
topics=(/clock)
if [[ " $* " == *" -- "* ]]; then
  while [[ "$1" != "--" ]]; do topics+=("$1"); shift; done
  shift
fi
for t in "${topics[@]}"; do
  until timeout 5 rostopic echo -n 1 "$t" >/dev/null 2>&1; do :; done
done
exec "$@"

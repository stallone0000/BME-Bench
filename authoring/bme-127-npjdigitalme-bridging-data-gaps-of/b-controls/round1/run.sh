#!/bin/bash
set -eu
id=bme-127-npjdigitalme-bridging-data-gaps-of
b=$PWD/authoring/$id/b-controls/round1
for c in "$@"; do
 mkdir -p "$b/logs/$c"
 docker run --rm --cpus 2 --memory 4g --network none -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b:/control:ro" -v "$b/logs/$c:/logs/verifier" -e CONTROL="$c" bmebench-b-$id:verify bash -ec '
 case $CONTROL in
 winner) cp -r /control/winner/* . ;;
 bypass) cp /control/bypass.py .; python3 bypass.py; cp bypass.py dataset/replay.py ;;
 strong|static) cp /control/encoder.py models/replay.py; cp /control/strong.py dataset/replay.py ;;
 nop) ;;
 *) exit 1 ;;
 esac
 /tests/test.sh' >"$b/logs/$c.log" 2>&1
 cat "$b/logs/$c/reward.txt"
done

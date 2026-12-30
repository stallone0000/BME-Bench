#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
mode=$1
suite=$2
out="$a/motion/$3"
mkdir -p "$out"
work=/controls/$mode
if [[ $mode == oracle ]]; then work=/solution/solve.sh; fi
docker run --rm --cpus 2 --network none --memory 3g --memory-swap 3g \
 -v "$t/tests:/hidden:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
 -v "$out:/logs/verifier" -e SEED="$suite" -e WORK="$work" "bmebench-a-$id:dev" bash -ec '
 cp -r /hidden /tests
 if [[ $SEED != dev ]]; then sed -i "s/781653/$SEED/" /tests/experiment.py; fi
 bash "$WORK"
 bash /tests/test.sh
 cat /logs/verifier/reward.txt
 cat /sys/fs/cgroup/memory.peak > /logs/verifier/memory || true'

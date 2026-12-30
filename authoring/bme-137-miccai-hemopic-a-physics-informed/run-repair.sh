#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
mode=$1
suite=$2
out="$a/repair/$3"
mkdir -p "$out"
work=/controls/$mode
if [[ $mode == oracle ]]; then work=/solution/solve.sh; fi
docker run --rm --cpus 2 --cpuset-cpus 5-9,15-19 --network none --memory 3g --memory-swap 3g \
 -v "$t/tests:/hidden:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
 -v "$out:/logs/verifier" -e SEED="$suite" -e WORK="$work" "bmebench-a-$id:dev" bash -ec '
 cp -r /hidden /tests
 if [[ $SEED != dev ]]; then sed -i "s/837191 if k < 5 else 6098341, i, k % 5/$SEED, i, k/" /tests/experiment.py; fi
 bash "$WORK"
 bash /tests/test.sh
 cat /logs/verifier/reward.txt
 cat /sys/fs/cgroup/cpu.stat > /logs/verifier/cpu-stat
 cat /sys/fs/cgroup/memory.peak > /logs/verifier/memory || true'

#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
t="$(dirname "$(dirname "$a")")/tasks/$(basename "$a")"
name="bmebench-a-$(basename "$a"):dev"
for run in "$@"; do
    init="/controls/$run/apply.sh"
    if [[ "$run" == oracle* ]]; then init=/solution/solve.sh;fi
    docker run --network none --rm --cpus 2 --memory=3g --memory-swap=3g \
      -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$t/tests:/tests:ro" \
      "$name" bash -ec '
        bash "$1"
        if [[ "$1" == /solution/* ]];then python3 smoke.py;fi
        t0=$(date +%s%N)
        bash /tests/test.sh
        echo elapsed_ms=$(( ($(date +%s%N) - t0) / 1000000 ))
        echo peak_bytes=$(cat /sys/fs/cgroup/memory.peak)
        echo reward=$(cat /logs/verifier/reward.txt)
      ' check "$init" > "$a/$run.log" 2>&1
    tail -4 "$a/$run.log"
done

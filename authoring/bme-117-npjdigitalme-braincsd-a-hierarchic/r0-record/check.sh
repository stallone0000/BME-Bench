#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
mkdir -p "$a/results"
for mode in nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2; do
    src="$a/a-controls/$mode"
    script=run.sh
    mount=/control
    if [[ $mode == oracle* ]]; then src="$t/solution"; script=solve.sh; mount=/solution; fi
    echo "$mode"
    docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
        -v "$src:$mount:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:dev" bash -ec '
        bash "$1"
        if [[ "$2" != nop && "$2" != standalone_bypass ]]; then python3 smoke.py >&2; fi
        start=$(date +%s%N)
        bash /tests/test.sh
        end=$(date +%s%N)
        echo "elapsed_ms=$(((end-start)/1000000))"
        echo "peak_bytes=$(cat /sys/fs/cgroup/memory.peak)"
        echo "reward=$(cat /logs/verifier/reward.txt)"
        ' runner "$mount/$script" "$mode" > "$a/results/$mode.log" 2> "$a/results/$mode.stderr"
    tail -n 3 "$a/results/$mode.log"
done

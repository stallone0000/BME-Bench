#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
mkdir -p "$a/results"
tag="bmebench-a-$id:r1"
if (( $# == 0 )); then
    docker build --network none -t "$tag" "$t/environment" >"$a/build.log" 2>&1
    docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$tag" >> "$a/build.log"
    set -- r0_winner strong_competent_baseline single_pattern fixed_transit decoupled_or_static standalone_bypass nop oracle1 oracle2
fi
for mode in "$@"; do
    src="$a/a-controls/$mode"; script=run.sh; mount=/control
    if [[ $mode == oracle* ]]; then src="$t/solution"; script=solve.sh; mount=/solution; fi
    echo "$mode"
    docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
        -v "$src:$mount:ro" -v "$t/tests:/tests:ro" "$tag" bash -ec '
        bash "$1" >&2
        if [[ "$2" != nop && "$2" != standalone_bypass ]]; then python3 smoke.py >&2; fi
        start=$(date +%s%N)
        bash /tests/test.sh >&2
        end=$(date +%s%N)
        echo "elapsed_ms=$(((end-start)/1000000))" >&2
        echo "peak_bytes=$(cat /sys/fs/cgroup/memory.peak)" >&2
        echo "reward=$(cat /logs/verifier/reward.txt)" >&2
        cat /logs/verifier/results.json
        ' runner "$mount/$script" "$mode" >"$a/results/$mode.json" 2>"$a/results/$mode.stderr"
    tail -n 3 "$a/results/$mode.stderr"
done

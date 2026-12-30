#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
im="bmebench-a-$id:dev"
mkdir -p "$a/runs"
for run in "$@"; do
    script="/controls/$run.sh"
    if [[ $run == oracle* ]]; then script=/solution/solve.sh; fi
    docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
        -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "$im" \
        bash -ec "bash $script; time bash /tests/test.sh; echo reward \$(cat /logs/verifier/reward.txt); echo peak \$(cat /sys/fs/cgroup/memory.peak)" > "$a/runs/$run.log" 2>&1
    cat "$a/runs/$run.log"
done

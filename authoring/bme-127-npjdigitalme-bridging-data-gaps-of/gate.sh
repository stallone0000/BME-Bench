#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
im="bmebench-a-$id:dev"
out="$a/runs/repair"
for run in "$@"; do
    script="/controls/$run/install.sh"
    tests="$t/tests"
    if [[ $run == oracle* ]]; then script=/solution/solve.sh; fi
    if [[ $run == oracle_val* ]]; then tests="$out/fresh"; fi
    if [[ $run == oracle_holdout* ]]; then tests="$out/holdout"; fi
    if [[ $run == oracle_unseen* ]]; then tests="$out/unseen"; fi
    docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
        -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$tests:/tests:ro" "$im" \
        bash -ec "bash $script; time bash /tests/test.sh >&2; echo peak \$(cat /sys/fs/cgroup/memory.peak) >&2; cat /logs/verifier/results.json; echo reward \$(cat /logs/verifier/reward.txt) >&2" > "$out/final/$run.json" 2> "$out/final/$run.log"
    tail -7 "$out/final/$run.log"
    tail -10 "$out/final/$run.json"
done

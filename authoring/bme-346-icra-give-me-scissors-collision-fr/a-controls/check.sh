#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
cd "$a"
sed "s/^SEED=.*/SEED=$(cat fresh.seed)/" "$t/tests/verify.py" > fresh.py
run_trial() {
    local name="$1" install="$2"
    local extra=()
    if [[ "$name" == fresh* ]]; then extra=(-v "$a/fresh.py:/tests/verify.py:ro"); fi
    if [[ "$install" == /solution/* ]]; then
        extra+=(-v "$t/solution:/solution:ro")
    else
        extra+=(-v "$a/a-controls:/controls:ro")
    fi
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network=none -v "$t/tests:/tests:ro" "${extra[@]}" bmebench-a-$id:dev bash -ec '
        "$1"
        if [[ "$1" == /solution/* ]]; then python3 smoke.py; fi
        start=$(date +%s%N)
        /tests/test.sh
        echo milliseconds "$((($(date +%s%N)-start)/1000000))"
        echo reward "$(cat /logs/verifier/reward.txt)"
        echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
    ' test "$install" > "logs/$name" 2>&1
    echo "$name"
    tail -6 "logs/$name"
}
for key in "$@"; do
    case "$key" in
        dev*|fresh*) run_trial "$key" /solution/solve.sh ;;
        *) run_trial "$key" "/controls/$key.sh" ;;
    esac
done

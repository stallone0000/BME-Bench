#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")" && pwd)"
id="$(basename "$a")"
t="$(dirname "$(dirname "$a")")/tasks/$id"
tag="bmebench-a-$id:dev"
mkdir -p "$a/records"
run_suite(){
    local mode=$1 suite=$2 rep=$3
    local options=() script=/controls/$mode.sh
    if [[ $mode == oracle ]]; then script=/solution/solve.sh; fi
    if [[ $suite == independent ]]; then
        sed "s/^SEED = .*/SEED = $(cat "$a/holdout.seed")/" "$t/tests/grade.py" > "$a/grade_fresh.py"
        options+=(-v "$a/grade_fresh.py:/tests/grade.py:ro")
    fi
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network none \
      -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "${options[@]}" "$tag" \
      bash -ec 'bash "$1"; if [ "$2" = oracle ]; then python3 smoke.py; fi; bash /tests/test.sh; cat /sys/fs/cgroup/memory.peak; cat /logs/verifier/reward.txt' -- "$script" "$mode" 2>&1 | tee "$a/records/$mode-$suite-$rep.log"
}
run_suite "$@"

#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$a/../../tasks/$id"
for mode in "$@"; do
    tests="$t/tests"
    action=/solution/solve.sh
    case "$mode" in
      stress*) tests="$a/stress" ;;
      dev*) ;;
      *) action="/controls/$mode.sh" ;;
    esac
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-352-$mode" \
      -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
      bmebench-a-$id:dev sh -ec "$action; /tests/test.sh; echo reward; cat /logs/verifier/reward.txt; echo peak; cat /sys/fs/cgroup/memory.peak" > "$a/runs/$mode.log" 2>&1
    tail -8 "$a/runs/$mode.log"
done

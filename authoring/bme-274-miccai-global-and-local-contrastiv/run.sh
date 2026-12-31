#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t="$(dirname "$(dirname "$a")")/tasks/$id"
image="bmebench-a-$id:dev"
mkdir -p "$a/final-logs"
for job in "$@"; do
    tests="$t/tests"
    case "$job" in
        dev*) entry=/solution/solve.sh ;;
        fresh*) entry=/solution/solve.sh; tests="$a/fresh" ;;
        blind*) entry=/solution/solve.sh; tests="$a/blind" ;;
        *) entry="/controls/$job.sh" ;;
    esac
    start=$(date +%s)
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --memory=3g --memory-swap=3g --network none \
        -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
        "$image" bash -ec "bash $entry; bash /tests/test.sh; cat /logs/verifier/reward.txt" >"$a/final-logs/$job" 2>&1
    echo "wall $(($(date +%s)-start))" >>"$a/final-logs/$job"
    tail -5 "$a/final-logs/$job"
done

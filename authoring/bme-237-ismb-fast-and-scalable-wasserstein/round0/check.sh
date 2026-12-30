#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
testdir="$t/tests"
variant=$1
if [[ $variant == stress* ]]; then
    testdir="$a/stress"
fi
entry="/controls/$variant.sh"
case "$variant" in dev*|stress*) entry=/solution/solve.sh;; esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none \
    -v "$testdir:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec '
    bash "$1"
    start=$(date +%s%N)
    bash /tests/test.sh
    echo elapsed_ms $(( ($(date +%s%N)-start)/1000000 ))
    echo bytes_peak $(cat /sys/fs/cgroup/memory.peak)
    echo reward $(cat /logs/verifier/reward.txt)
    ' bash "$entry" 2>&1 | tee "$a/$variant.log"

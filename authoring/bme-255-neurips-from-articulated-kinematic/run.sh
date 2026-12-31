#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$PWD
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
mode=$1
tests=${2:-$t/tests}
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network none \
    -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
    "bmebench-a-$id:dev" bash -ec '
    if [ "$1" = oracle ]; then /solution/solve.sh; else bash "/controls/$1.sh"; fi
    time /tests/test.sh
    cat /logs/verifier/reward.txt
    cat /sys/fs/cgroup/memory.peak
    ' _ "$mode"

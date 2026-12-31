#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
mode=$1
name=$2
dir="$t/solution"
tests="$t/tests"
if [[ $mode == unseen ]]; then tests="$a/unseen"; mode=dev; fi
if [[ $mode == blind ]]; then tests="$a/blind"; mode=dev; fi
if [[ $mode == stress ]]; then tests="$a/stress"; elif [[ $mode != dev ]]; then dir="$a/a-controls/$mode"; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --network none --memory=3g --memory-swap=3g -v "$dir:/solution:ro" -v "$tests:/tests:ro" "$tag" bash -ec '
    bash /solution/solve.sh
    start=$(date +%s%N)
    bash /tests/test.sh
    echo elapsed_ms=$((($(date +%s%N)-start)/1000000))
    echo peak_bytes=$(cat /sys/fs/cgroup/memory.peak)
    echo reward=$(cat /logs/verifier/reward.txt)' 2>&1 | tee "$a/$name.log"

#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
mode=$1
tests=${3:-$t/tests}
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" bmebench-a-$id:dev bash -ec 'bash /controls/install.sh "$1"; start=$(date +%s); bash /tests/test.sh; echo elapsed $(($(date +%s)-start)); echo memory_peak $(cat /sys/fs/cgroup/memory.peak)' -- "$mode" >"$a/logs/$2" 2>&1
tail -8 "$a/logs/$2"

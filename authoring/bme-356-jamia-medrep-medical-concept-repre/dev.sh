#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$a/a-controls:/controls:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec 'bash /controls/install.sh "$1"; shift; "$@"; cat /sys/fs/cgroup/memory.peak' -- "$@"

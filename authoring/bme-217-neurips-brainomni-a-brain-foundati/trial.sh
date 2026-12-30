#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
s=$t/solution
if [[ $1 != oracle ]]; then s=$a/a-controls/$1; fi
testdir=${2:-$t/tests}
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$s:/solution:ro" -v "$testdir:/tests:ro" "bmebench-a-$id:dev" bash -ec 'bash /solution/solve.sh; bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak'

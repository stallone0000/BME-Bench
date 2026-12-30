#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t="$a/../../tasks/$id"
ctrl="$a/a-controls/$1"
if [ "$1" = oracle ]; then ctrl=$t/solution; fi
tests="$t/tests"
if [[ "${2:-dev}" == measure* ]]; then
  tests=$a/$2
elif [ "${2:-dev}" = fresh ]; then
  tests=$a/validation
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g --name "sql-tag-$1-${2:-dev}-$$" -v "$tests":/tests:ro -v "$ctrl":/solution:ro bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh
python3 smoke.py
bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak'

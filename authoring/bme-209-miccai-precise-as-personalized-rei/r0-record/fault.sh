#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --memory=3g --memory-swap=3g --network none -v "$a/upstream-repo:/original:ro" -v "$a/fault_checks.py:/fault_checks.py:ro" \
 -v "$t/solution:/solution:ro" -v "${1:-$t/tests}:/tests:ro" -e PYTHONPATH=/workspace:/tests "bmebench-a-$id:dev" sh -c 'sh /solution/solve.sh; python3 /fault_checks.py'

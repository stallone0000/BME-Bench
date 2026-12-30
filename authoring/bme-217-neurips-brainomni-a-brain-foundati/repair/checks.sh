#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name sql-217-checks -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD/checks.py:/checks.py:ro" "bmebench-a-$id:dev" bash -ec 'python3 smoke.py; bash /solution/solve.sh; python3 smoke.py; PYTHONPATH=/workspace:/tests python3 /checks.py'

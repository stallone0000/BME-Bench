#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-217-$1" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD:/trial:ro" "bmebench-a-$id:dev" bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /trial/sample.py "$@"' -- "$@"

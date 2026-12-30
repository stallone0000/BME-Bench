#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=../../tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none --gpus all -v "$PWD/probe.py:/workspace/probe.py:ro" -v "$(realpath "$t/tests"):/tests:ro" -v "$(realpath "$t/solution"):/solution:ro" "bmebench-a-$id:dev" bash -c '/solution/solve.sh && PYTHONPATH=/tests python3 -u probe.py'

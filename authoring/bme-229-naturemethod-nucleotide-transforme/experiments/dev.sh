#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=../../tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none -e OPENBLAS_NUM_THREADS=2 --memory=3g --memory-swap=3g -v "$PWD:/devwork:ro" -v "$(realpath "$t/tests"):/tests:ro" -e PYTHONPATH=/tests:/workspace bmebench-a-$id:dev python3 /devwork/dev.py "$@"

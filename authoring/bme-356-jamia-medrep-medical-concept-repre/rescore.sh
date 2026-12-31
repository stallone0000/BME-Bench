#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$a/a-controls:/controls:ro" -v "$a/logs:/runs:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:dev" python3 /controls/recheck.py

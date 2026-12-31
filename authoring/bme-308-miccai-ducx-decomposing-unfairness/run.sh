#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" -v "$PWD/trial.py:/trial.py:ro" ${EXTRA:-} "bmebench-a-$id:dev" "$@"

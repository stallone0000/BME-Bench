#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
docker build -t "bmebench-a-$id:dev" "$t/environment"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec 'python3 smoke.py; /solution/solve.sh; python3 smoke.py'

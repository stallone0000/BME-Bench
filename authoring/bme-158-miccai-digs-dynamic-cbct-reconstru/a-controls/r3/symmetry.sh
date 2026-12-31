#!/bin/bash
set -eu
cd "$(dirname "$0")"
name=sql-bme158-symmetry
trap 'docker stop "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$name" --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --gpus all --memory=4096m --network=none -v "$PWD/symmetry.py:/tmp/symmetry.py:ro" -v "$PWD/trial-tests/phantom_sim.py:/tmp/phantom_sim.py:ro" -v "$PWD/../../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/solution:/solution:ro" bmebench-a-bme-158-miccai-digs-dynamic-cbct-reconstru:dev bash -ec "bash /solution/solve.sh; python3 /tmp/symmetry.py"

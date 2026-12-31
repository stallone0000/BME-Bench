#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none --name sql-281-probe -v "$(realpath "../../tasks/${PWD##*/}/solution"):/solution:ro" -v "$PWD/repair/probe.py:/workspace/probe.py:ro" "bmebench-a-${PWD##*/}:dev" bash -ec "bash /solution/solve.sh; python3 probe.py"

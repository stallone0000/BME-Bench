#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name sql-301-checks-$$ --memory=3g --memory-swap=3g --network=none -e PYTHONPATH=/tests:/workspace \
    -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/check_metrics.py:/check.py:ro" \
    "bmebench-a-$id:dev" bash -ec 'python3 /check.py; /solution/solve.sh; python3 smoke.py'

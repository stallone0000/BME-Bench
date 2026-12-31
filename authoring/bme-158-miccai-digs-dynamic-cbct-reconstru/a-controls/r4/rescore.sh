#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ../..)")
name=sql-bme158-rescore
trap 'docker stop "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --gpus all --memory=4096m --network=none --name "$name" \
  -v "$PWD/../../../../tasks/$id/tests:/tests:ro" -v "$PWD/../../b-controls-r3/ctrl6-r1win-upgraded/results.json:/original.json:ro" \
  -v "$PWD/rescore.py:/rescore.py:ro" -v "$PWD/results/ctrl6/console.log:/fresh.log:ro" \
  "bmebench-a-$id:dev" bash -ec 'PYTHONPATH=/tests:/workspace python3 /rescore.py' > ctrl6-scored.json

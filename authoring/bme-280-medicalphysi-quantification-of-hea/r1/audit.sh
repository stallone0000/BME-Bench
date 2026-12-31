#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=$(basename "$PWD")
name=sql-bme280-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$PWD/geometry_check.py:/workspace/geometry_check.py:ro" -v "$PWD/r1/audit.py:/workspace/audit.py:ro" -v "$PWD/../../tasks/$id/tests:/source:ro" "bmebench-a-$id:r1" bash -ec 'PYTHONPATH=/source python3 audit.py' | tee r1/audit.log

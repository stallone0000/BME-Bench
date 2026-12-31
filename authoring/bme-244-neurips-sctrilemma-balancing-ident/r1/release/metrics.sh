#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-244-neurips-sctrilemma-balancing-ident
task=$(realpath "../../../../tasks/$id")
box=sql-244-r1-metrics-$$
cleanup() { docker rm -f "$box" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$box" -v "$PWD/metric_check.py:/check.py:ro" -v "$task/tests:/tests:ro" "bmebench-a-$id:r1" python3 /check.py | tee metric-check.log

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ..)")
box="sql-244-r2-check-$$"
cleanup() { docker rm -f "$box" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$box" -v "$PWD/check_metrics.py:/workspace/check.py:ro" -v "$(realpath ../../../tasks/$id/tests/run_eval.py):/workspace/run_eval.py:ro" "bmebench-a-$id:r2" python3 check.py | tee "$1/check.log"

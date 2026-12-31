#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ..)
id=$(basename "$a")
t=$PWD/frozen
name=sql-a180-r2-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT HUP TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --name "$name" --network none --memory 4g --memory-swap 4g \
 -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD/confirmation:/validation:ro" -v "$PWD/calibration4/holdout:/holdout:ro" \
 -v "$PWD/calibration4/confirmation:/pilot:ro" -v "$PWD/audit.py:/audit.py:ro" "bmebench-a-$id:r2" bash -euc '
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
/solution/solve.sh
python3 smoke.py
python3 -IBu /audit.py'

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
T="$(realpath ../../tasks/$id)"
name="sql-220-scalar-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=4g --memory-swap=4g -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$PWD/round2/scalar.py:/check.py:ro" "bmebench-a-$id:r2" bash -ec '
bash /solution/solve.sh
python3 smoke.py
PYTHONPATH=/workspace:/tests python3 /check.py' |tee round2/scalar.log

#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
name=sql-217-check-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$PWD/checks.py:/checks.py:ro" "bmebench-a-$id:r2" bash -ec '
 bash /solution/solve.sh
 PYTHONPATH=/workspace:/tests python3 /checks.py' | tee checks.log

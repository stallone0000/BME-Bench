#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
name=sql-217-check-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$a/a-controls/r1_winner:/solution:ro" -v "$PWD/previous/tests:/tests:ro" -v "$PWD/witness.py:/checks.py:ro" -v "$a/a-controls/r1_winner/original.json:/original.json:ro" "bmebench-a-$id:r2" bash -ec '
 bash /solution/solve.sh
 PYTHONPATH=/workspace:/tests python3 /checks.py' | tee witness.log

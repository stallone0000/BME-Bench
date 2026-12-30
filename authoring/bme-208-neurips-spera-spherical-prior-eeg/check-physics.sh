#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
name=sql-208-physics-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" bmebench-a-$id:r1 bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /controls/physics_check.py'

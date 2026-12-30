#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
name="sql-bme225-regression-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --network none --memory=3g --memory-swap=3g --name "$name" \
  -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
  "bmebench-a-$id:dev" bash -ec '
    /solution/solve.sh
    python3 smoke.py
    python3 /controls/numerics.py
    python3 /controls/path_check.py
    python3 /controls/exhaustive.py
  ' | tee "$a/repair/regression.log"

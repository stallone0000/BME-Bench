#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
t=$a/../../tasks/$id
name=sql-a210-recheck-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory 4g -v "$base:/audit:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r1" python3 /audit/recheck.py >"$base/recheck.json"

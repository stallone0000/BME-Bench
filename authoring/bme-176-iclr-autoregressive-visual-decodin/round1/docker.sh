#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
id=$(basename "$here")
task=$(cd "../../tasks/$id" && pwd)
name="bme176-r1-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --memory=4g --memory-swap=4g --network=none \
    -v "${TESTS:-$task/tests}:/tests:ro" -v "$task/solution:/solution:ro" \
    -v "$here/a-controls:/controls:ro" -v "$here/dev:/devwork:ro" \
    "bmebench-a-$id:r1" bash -ec "$1"

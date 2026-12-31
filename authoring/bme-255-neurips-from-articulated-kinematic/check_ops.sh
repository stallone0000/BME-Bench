#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
name="sql-255-ops-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory=4g -v "$(realpath "../../tasks/$id/tests"):/tests:ro" \
    -v "$PWD/check_ops.py:/check.py:ro" -e PYTHONPATH=/workspace:/tests "bmebench-a-$id:r1" python3 /check.py

#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$(dirname "$PWD")")
t=$(realpath "../../../tasks/$id")
name=sql-297-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$t/tests:/tests:ro" -v "$PWD/check.py:/check.py:ro" bmebench-a-$id:r1 python3 /check.py | tee audit.log

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ..)")
name=sql-a180-r2-scores-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --name "$name" --network none --memory 4g --memory-swap 4g \
 -v "$PWD:/evidence:ro" -w /evidence "bmebench-a-$id:r2" python3 -B recheck.py

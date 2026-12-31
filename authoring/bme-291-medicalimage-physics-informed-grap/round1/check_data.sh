#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
name=sql-291-r1-data-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=3g --memory-swap=3g --name "$name" \
 -v "$PWD/../../tasks/$id/tests:/tests:ro" -v "$(realpath upstream-repo):/source:ro" -v "$PWD/check_data.py:/check_data.py:ro" \
 "bmebench-a-$id:r1" env PYTHONPATH=/tests python3 -B /check_data.py "$(cat runs-r1/fresh-seed)" | tee runs-r1/data.log

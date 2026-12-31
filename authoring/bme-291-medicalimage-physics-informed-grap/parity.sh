#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
name=sql-291-r2-parity-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=3g --memory-swap=3g --name "$name" \
 -v "$PWD/../../tasks/$id/tests:/tests:ro" -v "$(realpath upstream-repo):/source:ro" -v "$PWD/equivalence.py:/equivalence.py:ro" \
 "bmebench-a-$id:r2" python3 -B /equivalence.py | tee runs-r2/parity.log

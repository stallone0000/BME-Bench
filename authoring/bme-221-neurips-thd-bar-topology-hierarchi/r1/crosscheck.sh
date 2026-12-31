#!/bin/bash
set -eu
name=sql-221-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$a/r1/crosscheck.py:/check.py:ro" -v "$t/tests:/tests:ro" bmebench-a-$id:r1 env PYTHONPATH=/workspace:/tests python3 /check.py

#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
a=$PWD
t=$(realpath "../../tasks/$(basename "$a")")
name=sql-221-check-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" -v "$a/r2/check.py:/check.py:ro" -v "$t/tests:/tests:ro" -e PYTHONPATH=/workspace:/tests "bmebench-a-$(basename "$a"):r2" python3 /check.py

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ..)
i=${a##*/}
t=$(realpath ../../../tasks/$i)
name=sql-229-probe-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --name "$name" --network none --memory 4g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/paired.py:/paired.py:ro" -v "$PWD/calibration:/calibration:ro" -v "$PWD/validation:/validation:ro" bmebench-a-$i:r1 \
  python3 /paired.py

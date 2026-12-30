#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
task=$PWD/../../tasks/$id
name=bme169-a-r2-$BASHPID
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory=4g --memory-swap=4g \
    -v "$task/tests:/tests:ro" -v "$PWD/a-controls:/controls:ro" -v "$task/solution:/solution:ro" \
    bmebench-a-$id:r2 bash -ec 'bash /solution/solve.sh; python3 /controls/crosscheck.py; python3 smoke.py' | tee results/check.log

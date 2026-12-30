#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
id=${PWD##*/}
name=bme190-a-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network=none --memory=3g --memory-swap=3g -v "$(realpath "../../tasks/$id/tests"):/tests:ro" -v "$PWD/a-controls:/controls:ro" "bmebench-a-$id:r1" python3 /controls/check_truth.py | tee r1/truth.log

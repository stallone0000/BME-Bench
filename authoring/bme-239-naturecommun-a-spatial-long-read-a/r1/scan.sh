#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
container=sql-239-scan-$$
trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$container" --network none -v "$a/../../tasks/$id:/bench/tasks/$id:ro" -v "$PWD:/bench/authoring/$id/r1:ro" bmebench-a-$id:r1 python3 -B /bench/authoring/$id/r1/scan_sim.py | tee sim-scan.log

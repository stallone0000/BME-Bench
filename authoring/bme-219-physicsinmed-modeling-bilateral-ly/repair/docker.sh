#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
idtask=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$idtask
name=sql-bme219-$1-$$
shift
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$a/a-controls:/controls:ro" -v "$a/repair:/out" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" bmebench-a-$idtask:dev "$@"

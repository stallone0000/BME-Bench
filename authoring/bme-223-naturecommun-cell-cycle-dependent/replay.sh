#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-223-naturecommun-cell-cycle-dependent
tag=bmebench-a-$id:r2
t=$(realpath "../../easy-pool/${id}__round-1")
name=sql-223-a-replay-$$
dir="$PWD/runs/archived"
mkdir -p "$dir"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$t/tests:/tests:ro" -v "$dir:/logs/verifier" -v "$t/environment:/old:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec 'cp /old/{main.cpp,path.hpp} /workspace; /controls/r1_winner/run.sh; /tests/test.sh; cat /logs/verifier/reward.txt' 2>&1 | tee "$dir/run.log"

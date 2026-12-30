#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-223-naturecommun-cell-cycle-dependent
tag=bmebench-a-$id:dev
t=$(realpath "../../tasks/$id")
mode=$1
label=$2
extra=()
if [[ $label == fresh* ]]; then extra=(-v "$PWD/fresh.py:/tests/seed.py:ro"); fi
if [[ $mode == oracle ]]; then
    prep=/solution/solve.sh
    extra+=(-v "$t/solution:/solution:ro")
else
    prep=/controls/$mode.sh
    extra+=(-v "$PWD/a-controls:/controls:ro")
fi
name=sql-223-$label
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" -v "$t/tests:/tests:ro" "${extra[@]}" "$tag" bash -ec "$prep; /tests/test.sh; cat /sys/fs/cgroup/memory.peak; cat /logs/verifier/reward.txt" | tee "$label.log"

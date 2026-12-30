#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
A=authoring/bme-190-npjdigitalme-predict-gbm-a-multice
T=tasks/${A#authoring/}
IMG=bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:dev
which=$1
log=$2
suite=${3:-dev}
extra=()
if [[ $suite == blind ]]; then
    extra=(-v "$PWD/$A/blind.py:/tests/verify.py:ro")
fi
if [[ $suite == fresh ]]; then
    extra=(-v "$PWD/$A/holdout.py:/tests/verify.py:ro")
fi
entry=/controls/$which.sh
if [[ $which == oracle ]]; then
    entry=/solution/solve.sh
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --memory-swap=3g \
   -v "$PWD/$T/tests:/tests:ro" -v "$PWD/$T/solution:/solution:ro" -v "$PWD/$A/a-controls:/controls:ro" "${extra[@]}" "$IMG" \
   bash -ec 'cd /workspace; "$1"; python3 smoke.py; bash /tests/test.sh; echo "reward $(cat /logs/verifier/reward.txt)"; echo "memory_peak $(cat /sys/fs/cgroup/memory.peak)"' run "$entry" >"$A/$log.log" 2>&1
tail -n 3 "$A/$log.log"

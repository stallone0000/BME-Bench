#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
tag="bmebench-a-$id:dev"
mode=$1
label=$2
extra=()
setup=/solution/solve.sh
if [ "$mode" != oracle ]; then
    extra+=(-v "$a/a-controls/$mode:/control:ro")
    setup=/control/setup.sh
fi
if [[ "$label" = fresh* ]]; then
    extra+=(-v "$a/fresh.py:/tests/verify.py:ro")
fi
name=calibration-201-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory=3g --memory-swap=3g \
    -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "${extra[@]}" "$tag" \
    bash -ec "bash $setup; /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); echo peak=\$(cat /sys/fs/cgroup/memory.peak)" > "$a/$label.log" 2>&1
tail -3 "$a/$label.log"

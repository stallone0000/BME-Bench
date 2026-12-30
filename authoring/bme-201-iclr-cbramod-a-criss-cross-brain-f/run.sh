#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
tag="bmebench-a-$id:r1"
mode=$1
label=$2
extra=()
setup=/solution/solve.sh
tests=$t/tests
if [ "$mode" != oracle ]; then
    extra+=(-v "$a/a-controls/$mode:/control:ro")
    setup=/control/setup.sh
else
    extra+=(-v "$t/solution:/solution:ro")
fi
if [[ "$label" = archive* ]]; then
    old=$(realpath "$a/../../easy-pool/${id}__round-0")
    tests="$old/tests"
    extra+=(-v "$old/environment/bench.py:/workspace/bench.py:ro" -v "$old/environment/smoke.py:/workspace/smoke.py:ro")
fi
if [[ "$label" = fresh* ]]; then
    extra+=(-v "$a/r1/fresh.py:/tests/hidden_suite.py:ro")
fi
if [[ "$label" = audit* ]]; then
    extra+=(-v "$a:/audit:ro" -v "$(realpath "$a/upstream-repo"):/src:ro")
    setup="$setup; python3 /audit/parity.py; PYTHONPATH=/tests:/workspace python3 /audit/r1/audit.py; exit"
fi
name=calibration-201-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory=3g --memory-swap=3g \
    -v "$tests:/tests:ro" "${extra[@]}" "$tag" \
    bash -ec "bash $setup; if [[ '$mode' = oracle || '$mode' = r0_winner ]]; then python3 smoke.py; fi; /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); echo peak=\$(cat /sys/fs/cgroup/memory.peak); cat /logs/verifier/results.json" > "$a/r1/$label.log" 2>&1
head -6 "$a/r1/$label.log"

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Restrict /tests from unprivileged worker processes when mutable
chmod 700 /tests 2>/dev/null || true

cleanup() {
    rm -rf /tmp/bme_grade_* 2>/dev/null || true
}
trap cleanup EXIT

python3 /tests/grade.py
status=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"grader":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader","name":"exit","status":"fail","detail":"grader exited %d"}]}\n' "$status" > /logs/verifier/results.json
fi

exit 0

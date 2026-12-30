#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

cleanup() {
    rm -rf /tmp/bme210_verify_* 2>/dev/null || true
}
trap cleanup EXIT

if ! python3 /tests/grade.py; then
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_runtime":{"pass":0,"fail":1,"total":1}},"cases":[{"family":"grader_runtime","name":"grade_py_exit","pass":false,"detail":"grader exited unexpectedly"}]}\n' > /logs/verifier/results.json
    fi
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi
exit 0

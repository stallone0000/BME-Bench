#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

cleanup() {
    rm -rf /tmp/bmebench_verify_* 2>/dev/null || true
}
trap cleanup EXIT

if ! python3 /tests/verify.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"grader":{"passed":false,"pass":0,"total":1}},"cases":[{"id":"grader_crash","family":"grader","passed":false,"detail":"verify.py exited abnormally"}]}\n' > /logs/verifier/results.json
    fi
fi
exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

# Ensure deterministic failure record if anything exits unexpectedly
finalize_fallback() {
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"reward":0.0,"counts":{"total":1,"pass":0,"fail":1},"families":{"harness":{"pass":0,"fail":1}},"cases":[{"id":"harness_abort","family":"harness","pass":false,"detail":"grader exited before writing results"}]}\n' > /logs/verifier/results.json
    fi
}
trap finalize_fallback EXIT

# Protect /tests from unprivileged candidate worker access
chmod 700 /tests 2>/dev/null || true

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TORCH_NUM_THREADS=2

python3 /tests/grade.py
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "grade.py exited with status $rc" >&2
fi
exit 0

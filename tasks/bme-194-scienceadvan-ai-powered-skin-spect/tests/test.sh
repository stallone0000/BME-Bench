#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_VERIFY_ROOT="$(mktemp -d /tmp/bme194_test_XXXXXX)"
cleanup() {
    rm -rf "${TMP_VERIFY_ROOT}"
}
trap cleanup EXIT

export TMPDIR="${TMP_VERIFY_ROOT}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

if ! python3 -I /tests/grade.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_internal": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier_internal", "name": "grader_crash", "passed": false, "detail": "grade.py exited nonzero"}]}\n' > /logs/verifier/results.json
    fi
fi
exit 0

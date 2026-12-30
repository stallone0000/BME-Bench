#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_DIR="$(mktemp -d /tmp/bme_verifier_XXXXXX)"

cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

if ! python3 -B /tests/grader.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"name": "grader_crash", "family": "grader_error", "passed": false, "detail": "grader.py exited abnormally"}]}\n' > /logs/verifier/results.json
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

exit 0

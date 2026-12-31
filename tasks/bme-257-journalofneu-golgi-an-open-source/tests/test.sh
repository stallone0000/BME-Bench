#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_SCRATCH="$(mktemp -d /tmp/bme257_testsh.XXXXXX)"
cleanup() {
    rm -rf "${TMP_SCRATCH}"
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        echo '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"grader_crash": {"passed": false}}, "cases": []}' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

python3 /tests/grade.py
exit 0

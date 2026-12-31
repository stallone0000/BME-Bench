#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme278-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

timeout --signal=TERM --kill-after=10 570 python3 /tests/grade.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    printf "0.0\n" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_execution": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "grader_timeout_or_crash", "family": "grader_execution", "passed": false, "detail": "grade.py exited with code ${rc} without writing reward.txt"}]
}
EOF
fi

exit 0

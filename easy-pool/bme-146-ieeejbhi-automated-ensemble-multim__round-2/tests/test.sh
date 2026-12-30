#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier

TMP_GUARD_DIR=$(mktemp -d /tmp/bme146_test_XXXXXX)
cleanup() {
    rm -rf "$TMP_GUARD_DIR"
}
trap cleanup EXIT

timeout 585s python3 /tests/grader.py
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "all_passed": false,
  "families": {"integrity_and_hooks": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "integrity_and_hooks", "name": "grader_timeout_or_crash", "passed": false, "detail": {"exit_code": $RC}}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme201-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

if timeout --signal=TERM --kill-after=15 580 python3 /tests/b_grader.py; then
    :
else
    rc=$?
    if [ ! -f /logs/verifier/reward.txt ]; then
        cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "all_passed": false,
  "families": {"runtime_guard": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "runtime_guard", "id": "grader_timeout_or_crash", "passed": false, "detail": "exit_code=${rc}"}],
  "metrics": {}
}
EOF
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

# Always ensure valid reward.txt exists
if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

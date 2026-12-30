#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme_grader_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export TMPDIR="$TMP_WORK"

timeout --kill-after=10 590 python3 /tests/verify_main.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"watchdog": {"pass": 0, "fail": 1, "total": 1}},
  "cases": [{"id": "watchdog", "family": "watchdog", "pass": false, "detail": "Verifier exited with status ${rc} without writing results.json"}]
}
EOF
fi

exit 0

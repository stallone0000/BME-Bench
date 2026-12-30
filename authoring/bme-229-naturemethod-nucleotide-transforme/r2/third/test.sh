#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme229_verify_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout --signal=TERM --kill-after=10 580s python3 -u /tests/verify_driver.py
rc=$?

if [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"driver_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "driver_execution", "name": "verify_driver_completed", "passed": false, "detail": "Driver exited with code ${rc} without writing results"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

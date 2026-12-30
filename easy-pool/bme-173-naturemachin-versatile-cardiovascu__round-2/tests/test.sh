#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme173_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/tests"

set +e
timeout --signal=TERM --kill-after=10 550 python3 /tests/run_verifier.py
RC=$?
set -e

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    REASON="verifier_exited_${RC}"
    if [ "${RC}" -eq 124 ] || [ "${RC}" -eq 137 ]; then
        REASON="verifier_watchdog_timeout_550s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"timeout_or_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [
    {
      "name": "${REASON}",
      "family": "timeout_or_crash",
      "passed": false,
      "details": {"exit_code": ${RC}}
    }
  ]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

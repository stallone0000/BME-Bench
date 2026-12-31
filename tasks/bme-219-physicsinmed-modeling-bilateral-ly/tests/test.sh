#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK=$(mktemp -d /tmp/bme219-verify.XXXXXX)

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_WORK"

timeout --signal=TERM --kill-after=15 570 python3 /tests/verify_bme219.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    REASON="verifier_crashed_rc_${RC}"
    if [[ "$RC" -eq 124 ]] || [[ "$RC" -eq 137 ]]; then
        REASON="verifier_timeout_570s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "summary": {"error": "${REASON}", "exit_code": ${RC}},
  "cases": [{"family": "runtime", "name": "verifier_execution", "pass": false, "details": "${REASON}"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

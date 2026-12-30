#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_WORK="$(mktemp -d)"

cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

export TMPDIR="$TMPDIR_WORK"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=1
export VERIFIER_WORKSPACE="/workspace"
export VERIFIER_LOG_DIR="/logs/verifier"

rm -f /logs/verifier/results.json /logs/verifier/reward.txt

timeout --signal=TERM --kill-after=10 580 python3 -u /tests/verifier.py
RC=$?

if [[ ! -f /logs/verifier/results.json ]] || [[ ! -f /logs/verifier/reward.txt ]]; then
    if [[ $RC -eq 124 ]] || [[ $RC -eq 137 ]]; then
        REASON="verifier timed out or killed (exit code ${RC})"
    else
        REASON="verifier crashed without output (exit code ${RC})"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F0_fatal": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F0_fatal", "name": "worker_termination", "pass": false, "detail": "${REASON}"}],
  "metrics": {"exit_code": ${RC}}
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

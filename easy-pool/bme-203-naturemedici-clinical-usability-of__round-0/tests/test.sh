#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme203_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

timeout --signal=TERM --kill-after=10 560s python3 /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
    reason="verifier exited with code ${rc}"
    if [ "$rc" -eq 124 ]; then
        reason="verifier timed out after 560s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime_error", "name": "verifier_execution", "passed": false, "detail": "${reason}"}],
  "metrics": {"exit_code": ${rc}}
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

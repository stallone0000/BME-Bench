#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    chmod 755 /tests 2>/dev/null || true
    rm -rf /tmp/bme_ref_* /tmp/bme_worker_* 2>/dev/null || true
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout -k 15 1180 python3 /tests/verify_submission.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_watchdog": {"total": 1, "pass": 0, "fail": 1}},
  "summary": {"exit_code": ${rc}, "error": "verifier crashed or timed out before writing output"},
  "cases": [{"family": "verifier_watchdog", "name": "verifier_completion", "passed": false, "detail": {"exit_code": ${rc}}}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cleanup() {
    chmod 0755 /tests 2>/dev/null || true
    rm -rf /tmp/bme_ref_* /tmp/bme_work_* /tmp/bme_tmp_* 2>/dev/null || true
}
trap cleanup EXIT

timeout -k 10 1180 python3 /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_watchdog": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_watchdog", "name": "watchdog_or_crash", "passed": false, "detail": "exit_code=${rc}"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0

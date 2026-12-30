#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme121_clean_* /tmp/bme121_audit_* /tmp/bme121_id_* /tmp/bme121_bridge_* /tmp/bme121_bldtmp_* /tmp/bme121_smoke_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# Prevent unprivileged candidate processes from reading hidden verifier fixtures
chmod 700 /tests 2>/dev/null || true

python3 /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"family":"internal","name":"missing_results","passed":false,"detail":"verifier exited rc=%d without results.json"}]}\n' "$rc" > /logs/verifier/results.json
fi

exit 0

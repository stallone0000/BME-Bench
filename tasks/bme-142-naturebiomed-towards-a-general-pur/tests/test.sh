#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TMP_GUARD_DIR=""
cleanup() {
    if [ -n "${TMP_GUARD_DIR}" ] && [ -d "${TMP_GUARD_DIR}" ]; then
        rm -rf "${TMP_GUARD_DIR}"
    fi
    rm -rf /tmp/bme142_verify_* 2>/dev/null || true
}
trap cleanup EXIT

python3 /tests/verify.py
RC=$?

if [ "${RC}" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"grader","name":"verifier_crash","passed":false,"detail":"rc=%s"}]}\n' "${RC}" > /logs/verifier/results.json
    fi
fi
exit 0

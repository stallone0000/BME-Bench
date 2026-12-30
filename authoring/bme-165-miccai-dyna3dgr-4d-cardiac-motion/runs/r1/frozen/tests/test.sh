#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/{results.json,reward.txt}
chmod 700 /tests

cleanup() {
    rm -rf /tmp/bme165_* 2>/dev/null || true
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# 1180 s total test script watchdog inside 1200 s verifier allocation
timeout --signal=TERM --kill-after=10 1180 python3 /tests/grader.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"watchdog":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"watchdog","name":"grader_terminated","pass":false,"details":{"exit_code":%d}}]}\n' "$RC" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

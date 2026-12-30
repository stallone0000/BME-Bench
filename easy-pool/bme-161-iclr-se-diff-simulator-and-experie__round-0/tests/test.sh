#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR="${TMP_WORK}"

if ! python3 /tests/run_verifier.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_runtime","family":"verifier_crash","passed":false,"detail":"verifier process exited unexpectedly"}]}\n' > /logs/verifier/results.json
    fi
    printf '0.0\n' > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

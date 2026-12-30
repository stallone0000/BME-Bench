#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme154_test_XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONPATH="/workspace:/tests:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python3 /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[],"error":"verifier exited with code %d"}\n' "$rc" > /logs/verifier/results.json
fi

exit 0

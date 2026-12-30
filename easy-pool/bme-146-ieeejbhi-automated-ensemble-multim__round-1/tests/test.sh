#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme146_test_XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"runtime","name":"grader_crash","passed":false,"detail":{}}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

python3 /tests/grader.py
EXIT_CODE=$?
if [ "$EXIT_CODE" -ne 0 ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

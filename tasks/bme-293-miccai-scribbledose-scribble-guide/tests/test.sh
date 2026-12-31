#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme293_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"fatal":{"passed":false}},"cases":[{"family":"fatal","id":"verifier_crash","passed":false}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

python3 /tests/run_verifier.py
status=$?

if [ "$status" -ne 0 ]; then
    echo "Verifier exited with status $status" >&2
fi
exit 0

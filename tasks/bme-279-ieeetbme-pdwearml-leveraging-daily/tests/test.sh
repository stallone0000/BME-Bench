#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme279-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

python3 /tests/verify.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_crash","name":"verify_py_crashed","passed":false,"detail":"exit code %d"}]}\n' "$rc" > /logs/verifier/results.json
fi

exit 0

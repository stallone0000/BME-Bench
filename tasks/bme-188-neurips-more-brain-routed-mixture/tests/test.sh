#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme188-verify.XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"harness":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"harness","name":"incomplete","passed":false,"detail":"Verifier exited before writing results"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py
exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

TMP_GUARD=$(mktemp -d /tmp/bme225_guard_XXXXXX)
cleanup() {
    rm -rf "$TMP_GUARD"
}
trap cleanup EXIT

if ! python3 -B /tests/verify_b.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_runtime","family":"verifier_crash","passed":false,"detail":"verify_b.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
fi
exit 0

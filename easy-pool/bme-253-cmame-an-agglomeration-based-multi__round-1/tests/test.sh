#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_GUARD="$(mktemp -d /tmp/bme253_testsh.XXXXXX)"
cleanup() {
    rm -rf "$TMP_GUARD"
}
trap cleanup EXIT

if ! python3 /tests/verify.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_runtime","name":"verify_py_exit","passed":false,"detail":"verify.py exited nonzero"}]}\n' > /logs/verifier/results.json
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

exit 0

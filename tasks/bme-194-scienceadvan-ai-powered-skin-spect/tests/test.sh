#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
WORKDIR="$(mktemp -d /tmp/bme194-verify.XXXXXX)"

cleanup() {
    rm -rf "$WORKDIR"
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMBA_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

python3 -IB /tests/verify.py "$WORKDIR" /logs/verifier
EXIT_CODE=$?
if [ "$EXIT_CODE" -ne 0 ] && [ ! -f /logs/verifier/reward.txt ]; then
    printf "0.0\n" > /logs/verifier/reward.txt
fi
exit 0

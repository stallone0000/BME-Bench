#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme195_iso_*
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"fatal":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"fatal","name":"verifier_exit","passed":false,"detail":{"reason":"missing results.json"}}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1

timeout 575 python3 /tests/verify_suite.py || true
exit 0

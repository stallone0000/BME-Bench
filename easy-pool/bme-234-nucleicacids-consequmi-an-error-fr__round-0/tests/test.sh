#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme_verify.XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

# Fallback outputs in case Python crashes/OOMs before writing
write_failure_fallback() {
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_runtime","name":"runner_exit","passed":false,"detail":"verifier exited abnormally before writing results"}]}\n' > /logs/verifier/results.json
    fi
}

if ! g++ -O3 -std=c++17 -shared -fPIC /tests/ref_lev.cpp -o "$TMP_WORK/ref_lev.so"; then
    write_failure_fallback
    exit 0
fi

python3 /tests/verify.py "$TMP_WORK/ref_lev.so" /tests/tiles.npz || true
write_failure_fallback
exit 0

#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme169-verify-XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{},"cases":[{"family":"runner","name":"missing_results","pass":false,"detail":"verifier exited without writing results.json"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

python3 /tests/run_verifier.py || true
exit 0

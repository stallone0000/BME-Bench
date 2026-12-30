#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

STAGING_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

python3 /tests/run_verifier.py \
    --workspace /workspace \
    --staging "$STAGING_DIR" \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt
RC=$?

if [ "$RC" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"F0_fatal":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"F0_fatal","name":"verifier_exit","passed":false,"detail":"rc=%s"}]}\n' "$RC" > /logs/verifier/results.json
    fi
fi

exit 0

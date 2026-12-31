#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme239_verify_* 2>/dev/null || true
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

if ! python3 -B /tests/verify.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","name":"verifier_crash","passed":false,"detail":"verify.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
fi

exit 0

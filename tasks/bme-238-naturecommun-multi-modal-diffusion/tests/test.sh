#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme238-verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

if ! python3 /tests/run_verifier.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"harness":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"harness","name":"verifier_exit","passed":false,"detail":"run_verifier.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
    printf '0.0\n' > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

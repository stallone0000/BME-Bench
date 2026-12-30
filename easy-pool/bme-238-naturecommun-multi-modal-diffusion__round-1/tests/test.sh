#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme238_verify.XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="$TMP_WORK"

if ! python3 /tests/grade.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"fatal":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"fatal","name":"grader_crash","pass":false,"detail":"grade.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
    printf '0.0\n' > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

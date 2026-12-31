#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bmebench_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export TMPDIR="$TMP_DIR"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

if ! python3 /tests/grader.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_crash","name":"grader_execution","status":"fail","detail":"grader exited abnormally"}]}\n' > /logs/verifier/results.json
    fi
fi

exit 0

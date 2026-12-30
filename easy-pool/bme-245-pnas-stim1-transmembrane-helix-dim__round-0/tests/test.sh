#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier
TMP_WORKDIR="$(mktemp -d /tmp/bmebench_test_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORKDIR}"
}
trap cleanup EXIT

export TMPDIR="${TMP_WORKDIR}"

if ! python3 /tests/grade.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_error":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_error","name":"grader_crash","passed":false,"detail":"grade.py exited nonzero"}]}\n' > /logs/verifier/results.json
    fi
fi

exit 0

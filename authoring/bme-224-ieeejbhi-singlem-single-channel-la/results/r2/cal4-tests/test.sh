#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme_verify_sh.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

python3 /tests/grade.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"harness":{"pass":0,"fail":1,"passed":false}},"cases":[{"family":"harness","name":"grader_crash","passed":false,"detail":"grade.py exited %d without writing results.json"}]}\n' "${RC}" > /logs/verifier/results.json
fi

exit 0

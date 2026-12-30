#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_GUARD="$(mktemp -d /tmp/bmebench_testsh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_GUARD"
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"family":"verifier","name":"abnormal_exit","passed":false,"detail":"grader exited before writing results.json"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

python3 /tests/grade.py
exit 0

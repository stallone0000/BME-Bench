#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK=""
cleanup() {
    if [ -n "${TMP_WORK}" ] && [ -d "${TMP_WORK}" ]; then
        rm -rf "${TMP_WORK}"
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grade.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"fatal":{"passed":false}},"cases":[{"family":"fatal","name":"grader_crash","passed":false,"detail":"grader exited without results.json"}]}' > /logs/verifier/results.json
fi
exit 0

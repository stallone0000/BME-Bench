#!/bin/sh
set -u

mkdir -p /logs/verifier

cleanup() {
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_crash","name":"verifier_execution","passed":false,"detail":"verifier exited before writing results"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grade.py
rc=$?
if [ "$rc" -ne 0 ] && [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
exit 0

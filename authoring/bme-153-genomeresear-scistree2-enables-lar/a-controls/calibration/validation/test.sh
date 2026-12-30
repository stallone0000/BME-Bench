#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/results.json

# Guarantee reward.txt and results.json exist even if verifier terminates abnormally
cleanup() {
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        echo '{"counts":{"total":0,"pass":0,"fail":1},"families":{},"cases":[],"error":"verifier_aborted"}' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH="/workspace:/tests"

python3 /tests/run_verifier.py
rc=$?

if [ "$rc" -ne 0 ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
exit 0

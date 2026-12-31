#!/bin/bash
set -eu
cd /tests
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"reward":0.0,"detail":"incomplete execution"}' > /logs/verifier/results.json
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
if PYTHONPATH=/opt/fixed timeout 600 python3 -B /tests/bench.py "${1:-4186932}"; then
    echo 1.0 > /logs/verifier/reward.txt
fi

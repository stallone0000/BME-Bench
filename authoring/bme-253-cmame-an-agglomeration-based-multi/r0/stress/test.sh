#!/bin/bash
set -eu
cd /tests
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
if PYTHONPATH=/opt/fixed python3 -B /tests/bench.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

#!/bin/sh
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
if python3 -IB verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

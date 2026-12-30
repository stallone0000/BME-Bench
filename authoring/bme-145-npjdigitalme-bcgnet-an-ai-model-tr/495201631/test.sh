#!/bin/bash
set -eu
cd /workspace
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if timeout -k 5 570 python3 -IB /tests/verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

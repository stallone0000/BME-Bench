#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
if python3 -I -B grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

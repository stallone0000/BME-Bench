#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
cd /tests
if python3 -B grade.py; then
    echo 1 > /logs/verifier/reward.txt
fi

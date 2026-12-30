#!/bin/bash
set -eu
mkdir -p /logs/verifier
reward=/logs/verifier/reward.txt
echo 0.0 > "$reward"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /tests
if python3 -I -B /tests/verify.py; then
    echo 1.0 > "$reward"
fi

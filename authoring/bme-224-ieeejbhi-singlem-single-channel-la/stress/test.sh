#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt
cd /workspace
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
if python3 -I -u /tests/verify.py; then
    printf '1.0\n' > /logs/verifier/reward.txt
fi

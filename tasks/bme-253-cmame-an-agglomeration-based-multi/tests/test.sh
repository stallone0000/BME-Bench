#!/bin/bash
set -eu
mkdir -p /logs/verifier
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
echo 0.0 > /logs/verifier/reward.txt
python3 /tests/verify.py "$@" || echo 0.0 > /logs/verifier/reward.txt

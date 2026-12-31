#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
timeout -k 5 570 python3 -IB /tests/verify.py || exit 0

#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
if timeout -k 5 575 python3 -IB /tests/verify.py; then
    echo 1.0 >/logs/verifier/reward.txt
fi

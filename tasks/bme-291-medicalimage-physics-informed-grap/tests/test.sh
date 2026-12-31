#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
timeout -k 3 580 python3 -IB /tests/verify.py || exit 0

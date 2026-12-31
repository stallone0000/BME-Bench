#!/bin/bash
set -eu
cd /tests
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
if python3 -IB verify.py; then echo 1 > /logs/verifier/reward.txt; fi

#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if timeout -k 5 580 python3 -IB "$(dirname "$0")/verify.py"; then
    echo 1.0 > /logs/verifier/reward.txt
fi

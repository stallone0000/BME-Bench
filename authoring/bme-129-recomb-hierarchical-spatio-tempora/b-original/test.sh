#!/bin/sh
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tests
if python3 -IB grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

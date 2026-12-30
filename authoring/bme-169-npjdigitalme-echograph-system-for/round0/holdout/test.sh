#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if timeout 560 python3 -I -B /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

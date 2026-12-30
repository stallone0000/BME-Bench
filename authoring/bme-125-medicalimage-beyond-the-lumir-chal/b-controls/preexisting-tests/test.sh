#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
cd /tests
if /usr/bin/python3 -I -B /tests/verify.py; then
    printf '1.0\n' > /logs/verifier/reward.txt
fi

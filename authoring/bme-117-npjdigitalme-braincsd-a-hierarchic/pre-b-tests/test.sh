#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
if timeout -k 5s 570s python3 -I -B verify.py; then
    printf '1.0\n' > /logs/verifier/reward.txt
fi

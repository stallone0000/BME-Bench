#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if timeout -k 5 550 /usr/bin/python3 -I -B verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

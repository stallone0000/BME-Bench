#!/bin/bash
set -eu
cd /tests
if ! mountpoint -q /tests; then chmod 700 /tests; fi
mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if /usr/bin/python3 -IB /tests/check.py; then
    printf '1.0\n' > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

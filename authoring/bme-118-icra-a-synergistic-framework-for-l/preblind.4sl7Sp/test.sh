#!/bin/bash
set -eu
umask 022
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
chmod 700 /tests 2>/dev/null || true
if OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 560 python3 -IBu grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

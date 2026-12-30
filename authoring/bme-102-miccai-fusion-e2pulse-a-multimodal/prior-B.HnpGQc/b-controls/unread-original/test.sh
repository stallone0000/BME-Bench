#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if timeout --kill-after=5 570 /usr/bin/python3 -IB /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

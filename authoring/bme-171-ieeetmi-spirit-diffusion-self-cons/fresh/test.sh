#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 5s 570s /usr/bin/python3 -IB /tests/grade.py || echo 0.0 > /logs/verifier/reward.txt

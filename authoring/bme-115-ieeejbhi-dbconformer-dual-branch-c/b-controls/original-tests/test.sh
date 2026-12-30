#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tests
if timeout -k 5 540 python3 -IBu /tests/grade.py; then
  echo 1.0 > /logs/verifier/reward.txt
fi

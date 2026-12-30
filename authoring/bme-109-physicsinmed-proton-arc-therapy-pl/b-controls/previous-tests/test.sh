#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -IB /tests/verify.py || exit 0

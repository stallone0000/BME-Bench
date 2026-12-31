#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' >/logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
cd /tests
chmod 700 /tests 2>/dev/null || true
python3 -IB grade.py || echo "Submission rejected"

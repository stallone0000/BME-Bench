#!/bin/sh
set -u
mkdir -p /logs/verifier
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export MKL_NUM_THREADS=2
python3 /tests/run_verify.py
rc=$?
if [ ! -f /logs/verifier/reward.txt ]; then
  echo "0.0" > /logs/verifier/reward.txt
fi
exit 0

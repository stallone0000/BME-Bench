#!/bin/bash
set -eu
mkdir -p /logs/verifier
reward=/logs/verifier/reward.txt
echo 0.0 > "$reward"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
if python3 -I -B /tests/verify.py; then
    echo 1.0 > "$reward"
fi
cat "$reward"

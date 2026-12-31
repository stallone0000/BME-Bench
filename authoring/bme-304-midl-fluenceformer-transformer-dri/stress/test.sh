#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /workspace
sha256sum -c /tests/frozen.sha256
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
if python3 -IB /tests/verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

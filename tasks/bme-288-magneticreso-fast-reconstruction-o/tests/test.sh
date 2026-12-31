#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
cd /tests
if sha256sum --check fixed.sha256 && python3 -IB grade.py; then
    echo 1.0 >/logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

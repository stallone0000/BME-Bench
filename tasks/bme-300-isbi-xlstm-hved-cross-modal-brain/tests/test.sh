#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
cd /tests
if timeout -k 5 560 python3 -EsB grade.py > /logs/verifier/results.txt; then
    if grep -qx 'reward 1' /logs/verifier/results.txt; then
        echo 1.0 > /logs/verifier/reward.txt
    fi
fi
cat /logs/verifier/results.txt

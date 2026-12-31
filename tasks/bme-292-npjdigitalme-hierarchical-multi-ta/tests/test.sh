#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd "$(dirname "$0")"
if ! mountpoint -q .; then chmod 700 .; fi
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TORCH_NUM_THREADS=2
if timeout -k 5 550 /usr/bin/python3 -IB grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

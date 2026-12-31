#!/bin/sh
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
if timeout --kill-after=5 550 python3 -I -B "$(dirname "$0")/verify.py"; then
    echo 1.0 > /logs/verifier/reward.txt
fi

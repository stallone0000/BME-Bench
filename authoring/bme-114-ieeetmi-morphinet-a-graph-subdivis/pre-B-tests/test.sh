#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$(realpath "$0")")"
if python3 -IB verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

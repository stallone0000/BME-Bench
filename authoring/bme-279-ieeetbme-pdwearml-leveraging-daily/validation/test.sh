#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
cd /tests
if python3 -IB -c 'import sys; sys.path.insert(0, "/tests"); import verify; sys.exit(0 if verify.main() else 1)'; then
    printf '1.0\n' > /logs/verifier/reward.txt
fi

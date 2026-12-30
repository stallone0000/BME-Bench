#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import verify; sys.exit(0 if verify.main(1209610704) else 1)'; then
    echo 1.0 > /logs/verifier/reward.txt
fi

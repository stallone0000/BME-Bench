#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
if python3 -IB -c 'import sys,runpy; sys.path.insert(0,"."); runpy.run_path("verify.py",run_name="__main__")'; then
    echo 1.0 > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

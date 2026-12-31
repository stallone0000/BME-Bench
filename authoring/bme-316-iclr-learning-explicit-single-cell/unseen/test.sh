#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
if python3 -IB -c 'import sys,runpy; sys.path.insert(0,"/tests"); runpy.run_path("/tests/grade.py",run_name="__main__")'; then
    echo 1.0 > /logs/verifier/reward.txt
fi

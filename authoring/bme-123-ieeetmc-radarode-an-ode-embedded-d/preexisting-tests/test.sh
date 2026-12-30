#!/bin/bash
set -eu
umask 022
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if /usr/bin/python3 -I -B /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

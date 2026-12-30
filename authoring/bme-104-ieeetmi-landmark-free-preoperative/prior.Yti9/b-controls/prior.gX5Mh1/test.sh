#!/bin/bash
set -eu
cd /tests
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
perm="$(stat -c %a /tests)"
if chmod 700 /tests 2>/dev/null; then
    trap 'chmod "$perm" /tests' EXIT
fi
if /usr/bin/python3 -IB /tests/verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

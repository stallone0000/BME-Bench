#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd "$(dirname "$0")"
# The main container remains root. Both numerical workers run without
# access to the private phantom source or the verifier reward.
chmod 700 hidden 2>/dev/null || true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 5 540 /usr/bin/python3 -IB grade.py || exit 0

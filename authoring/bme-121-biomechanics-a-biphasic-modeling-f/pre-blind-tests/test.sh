#!/bin/bash
set -eu
mkdir -p /logs/verifier
reward=/logs/verifier/reward.txt
echo 0.0 > "$reward"
cd "$(dirname "$0")"
chmod 600 phantoms.py 2>/dev/null || true
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if timeout -k 3s 565s /usr/bin/python3 -IB grade.py; then
    echo 1.0 > "$reward"
fi
cat "$reward"

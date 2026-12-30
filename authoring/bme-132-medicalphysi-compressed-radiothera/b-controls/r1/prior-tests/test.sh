#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
dir=$(mktemp -d)
cleanup() { rm -rf -- "$dir"; }
trap cleanup EXIT
chmod 711 "$dir"
chmod 700 /tests /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
python3 -I -B fallback.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
timeout -k 2 548 python3 -I -B verify.py "$dir" || exit 0

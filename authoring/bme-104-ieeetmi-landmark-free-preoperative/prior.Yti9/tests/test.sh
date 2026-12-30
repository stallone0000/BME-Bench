#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"pass":false}]}' >/logs/verifier/results.json
dir=$(mktemp -d)
cleanup() { rm -rf -- "$dir"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
python3 -IB verify.py "$dir" || exit 0

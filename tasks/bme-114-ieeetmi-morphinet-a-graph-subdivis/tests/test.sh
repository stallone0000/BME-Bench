#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >/logs/verifier/results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 755 "$work"
cd /tests
chmod 700 /tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -IB /tests/verify.py "$work" || echo "Verification failed"

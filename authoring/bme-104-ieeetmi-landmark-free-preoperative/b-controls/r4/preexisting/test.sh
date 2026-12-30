#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
printf '0.0\n' > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 700 /tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -IB /tests/grade.py "$work"

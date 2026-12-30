#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >results.json
temp=$(mktemp -d)
cleanup() { rm -rf -- "$temp"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 2 593 /usr/bin/python3 -IB /tests/grade.py "$temp" || echo 0.0 >reward.txt

#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >results.json
work=$(mktemp -d)
cleanup() { chmod 755 /logs/verifier; rm -rf -- "$work"; }
trap cleanup EXIT
chmod 755 "$work"
chmod 700 /tests /logs/verifier
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
timeout -k 3 575 /usr/bin/python3 -IB /tests/grade.py "$work" || exit 0

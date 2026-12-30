#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
printf '0.0\n' >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"error":"verifier interrupted"}]}' >results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 700 /tests 2>/dev/null || true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -IB /tests/grade.py "$tmp"

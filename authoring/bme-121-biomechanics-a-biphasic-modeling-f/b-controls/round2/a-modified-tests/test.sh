#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
chmod 755 "$tmp"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout -k 3 565 python3 -IB /tests/grade.py "$tmp" && echo 1.0 >reward.txt
exit 0

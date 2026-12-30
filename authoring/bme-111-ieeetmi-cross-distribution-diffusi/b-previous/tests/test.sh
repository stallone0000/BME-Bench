#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
chmod 700 . /tests
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > results.json
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
chmod 755 "$tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
timeout -k 2 590 python3 -IB /tests/grade.py "$tmp" || echo 0.0 > reward.txt

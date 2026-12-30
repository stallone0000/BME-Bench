#!/bin/bash
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier /tests
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":36,"pass":0,"fail":36},"families":{},"cases":[],"error":"grader interrupted"}' > /logs/verifier/results.json
temp=$(mktemp -d)
cleanup() { rm -rf "$temp"; }
trap cleanup EXIT
chmod 755 "$temp"
cp /tests/worker.py "$temp/"
chmod 644 "$temp/worker.py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
timeout -k 5 565 python3 -IB /tests/grade.py "$temp/worker.py" || exit 0

#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"Execution":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"Execution","name":"monitor","passed":false}]}' > /logs/verifier/results.json
temp=$(mktemp -d)
cleanup() { rm -rf -- "$temp"; }
trap cleanup EXIT
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tests
timeout -k 3 580 python3 -IB /tests/monitor.py "$temp" || true

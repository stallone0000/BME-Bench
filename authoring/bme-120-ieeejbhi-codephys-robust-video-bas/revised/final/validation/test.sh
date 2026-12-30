#!/bin/bash
set -eu
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"grader interruption","passed":false}]}' >/logs/verifier/results.json
temp=$(mktemp -d)
cleanup() { rm -rf -- "$temp"; }
trap cleanup EXIT
cd "$temp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 5 570 python3 -IB /tests/grade.py || true

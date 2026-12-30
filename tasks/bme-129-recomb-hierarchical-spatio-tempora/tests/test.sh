#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"execution","name":"guard","passed":false}]}' > /logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
timeout -k 4 570 python3 -IB /tests/grade.py "$tmp" || echo 0.0 > /logs/verifier/reward.txt

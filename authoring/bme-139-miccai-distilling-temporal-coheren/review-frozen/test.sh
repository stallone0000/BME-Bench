#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
printf '0.0\n' >reward.txt
printf '%s\n' '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"error":"verifier interrupted"}]}' > results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /tests
timeout -k 4 575 python3 -IB verify.py "$tmp" || exit 0

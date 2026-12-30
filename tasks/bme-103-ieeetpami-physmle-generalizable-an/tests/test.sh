#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"timeout or verifier failure","passed":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /tests
timeout -k 2s 570s python3 -I -B -c 'import sys; sys.path.insert(0,"/tests"); import grade' "$tmp" || echo 'Verification terminated'

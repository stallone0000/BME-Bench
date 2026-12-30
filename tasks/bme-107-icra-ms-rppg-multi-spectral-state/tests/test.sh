#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":151,"pass":0,"fail":151},"families":{},"cases":[],"failure":"verifier interrupted"}' > /logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tests
timeout -k 3 590 python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import verify' "$tmp" || exit 0

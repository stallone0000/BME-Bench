#!/bin/bash
set -eu
mkdir -p /logs/verifier
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
cd /tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"timeout or verifier startup failure","pass":false}]}' > /logs/verifier/results.json
timeout -k 2 585 /usr/bin/python3 -IB verify.py "$tmp" || exit 0
cp "$tmp/results.json" /logs/verifier/
cp "$tmp/reward.txt" /logs/verifier/

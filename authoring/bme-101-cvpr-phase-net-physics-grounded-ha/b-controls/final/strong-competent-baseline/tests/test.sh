#!/bin/bash
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier /tests
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"fail":1}},"cases":[{"family":"execution","name":"timeout or crash","passed":false}]}' > /logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
cp /tests/*.py "$tmp/"
cd "$tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 3 580 python3 -IB verify.py || echo 0.0 > /logs/verifier/reward.txt

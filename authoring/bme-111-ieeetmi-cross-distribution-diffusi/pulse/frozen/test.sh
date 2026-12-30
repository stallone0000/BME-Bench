#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
chmod 755 .
chown root:root .
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > results.json
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
chmod 700 /tests
chmod 755 "$tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python3 -IB /tests/watch.py "$tmp" || exit 0

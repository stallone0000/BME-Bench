#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":12,"pass":0,"fail":12},"families":{},"cases":[],"error":"verifier interrupted"}' > results.json
chmod 700 /tests
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
cp /tests/worker.py "$tmp/"
chmod 644 "$tmp/worker.py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
timeout -k 2 548 python3 -IB /tests/run.py "$tmp" || true

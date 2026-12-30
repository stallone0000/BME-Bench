#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
chmod 700 /tests /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":120,"pass":0,"fail":120},"families":{},"cases":[],"error":"verifier interrupted"}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3 -IB -c 'import sys;sys.path.insert(0,"/tests");import verify;verify.main()' "$tmp"

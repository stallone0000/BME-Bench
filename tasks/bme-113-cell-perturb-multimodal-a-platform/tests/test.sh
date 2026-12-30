#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 755 "$work"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":13,"pass":0,"fail":13},"families":{},"cases":[{"error":"verifier deadline or initialization failure"}]}' >/logs/verifier/results.json
timeout -k 3 580 /usr/bin/python3 -IB grade.py "$work" || exit 0

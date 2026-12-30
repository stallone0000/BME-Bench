#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"startup","passed":false}]}' >/logs/verifier/results.json
cd /tests
chmod 700 /tests /logs/verifier
work=$(mktemp -d)
cleanup() { rm -rf "$work"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 5 580 python3 -EBs grade.py "$work" || true

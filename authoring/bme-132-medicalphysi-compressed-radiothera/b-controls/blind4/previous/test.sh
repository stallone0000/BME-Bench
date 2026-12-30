#!/bin/bash
set -eu
umask 022
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
cd /tests
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":12,"pass":0,"fail":12},"families":{},"cases":[]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -IB /tests/watch.py "$tmp" || echo 0.0 >/logs/verifier/reward.txt

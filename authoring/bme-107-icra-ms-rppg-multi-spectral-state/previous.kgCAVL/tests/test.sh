#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
export TMPDIR="$tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >/logs/verifier/results.json
timeout -k 3 580 python3 -IB verify.py || exit 0

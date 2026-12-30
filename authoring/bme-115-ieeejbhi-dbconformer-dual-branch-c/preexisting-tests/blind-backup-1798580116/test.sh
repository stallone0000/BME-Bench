#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /workspace
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
export TMPDIR="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"timeout or crash","pass":false}]}' > /logs/verifier/results.json
timeout -k 5 540 python3 -IB /tests/judge.py || exit 0

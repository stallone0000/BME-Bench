#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > results.json
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout -k 3 585 python3 -B /tests/check.py "$tmp" || echo 'Verification interrupted'

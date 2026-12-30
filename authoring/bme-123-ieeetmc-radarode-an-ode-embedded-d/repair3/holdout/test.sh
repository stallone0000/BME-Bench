#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf '0.0\n' >/logs/verifier/reward.txt
printf '%s\n' '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >/logs/verifier/results.json
timeout -k 5 575 python3 -IB grade.py "$tmp" || true

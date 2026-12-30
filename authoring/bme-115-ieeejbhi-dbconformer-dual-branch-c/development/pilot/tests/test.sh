#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
printf '0.0\n' > reward.txt
printf '%s\n' '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > results.json
scratch=$(mktemp -d)
cleanup() { rm -rf "$scratch"; }
trap cleanup EXIT
export TMPDIR="$scratch" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /tests
timeout -k 3 540 python3 -IB /tests/grade.py || exit 0

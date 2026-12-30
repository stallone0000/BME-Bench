#!/bin/bash
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier /tests
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"timeout_or_crash","passed":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
timeout -k 5 570 python3 -I -B /tests/grade.py "$tmp" || echo 'Verifier stopped'

#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"startup":false},"cases":[{"name":"startup","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { chmod 755 /logs/verifier; rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -I -B grade.py "$tmp"

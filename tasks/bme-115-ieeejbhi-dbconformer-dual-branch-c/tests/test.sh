#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"launch":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"launch","passed":false}]}' >/logs/verifier/results.json
cd /tests
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
python3 -B supervise.py "$tmp/results" || true

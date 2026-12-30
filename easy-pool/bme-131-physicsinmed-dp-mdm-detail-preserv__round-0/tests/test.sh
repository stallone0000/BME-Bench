#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"interrupted","passed":false}]}' >/logs/verifier/results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tests
chmod 755 /tests
chmod 600 check.py scans.py
chmod 644 worker.py
chmod 700 /logs/verifier
/usr/bin/python3 -IB -c 'import sys;sys.path.insert(0,"/tests");import check' "$work" || true

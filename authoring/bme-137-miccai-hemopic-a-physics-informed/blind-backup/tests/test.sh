#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","passed":false}]}' > /logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { chmod 755 /logs/verifier; rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
chmod 700 /tests /logs/verifier
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
timeout -k 3 580 python3 -EB /tests/grade.py "$tmp" || echo 0.0 > /logs/verifier/reward.txt

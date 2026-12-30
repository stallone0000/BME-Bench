#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /workspace
sha256sum --check /tests/immutable.sha256 || exit 0
cd /logs/verifier
timeout -k 5 575 python3 -IB /tests/evaluate.py "$tmp" || exit 0

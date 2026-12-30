#!/bin/bash
set -eu
mkdir -p /logs/verifier
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
cd /tests
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo 0.0 > /logs/verifier/reward.txt
python3 -IB assess.py "$tmp" init
timeout -k 3 570 python3 -IB assess.py "$tmp" || echo "Assessment stopped"
if [ -f "$tmp/results.json" ]; then
  cp "$tmp/results.json" /logs/verifier/results.json
  cp "$tmp/reward.txt" /logs/verifier/reward.txt
fi

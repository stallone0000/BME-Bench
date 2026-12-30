#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"error":"grader interrupted"}]}' > /logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /tests
python3 -IB grade.py "$tmp" || echo 'Verification failed'

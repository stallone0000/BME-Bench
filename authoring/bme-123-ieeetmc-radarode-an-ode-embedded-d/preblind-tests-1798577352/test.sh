#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"passed":false,"error":"verification interrupted"}]}' > /logs/verifier/results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 711 "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /tests
timeout -k 3 590 python3 -B -E -s grade.py "$work" || echo 'Verification failed or timed out'

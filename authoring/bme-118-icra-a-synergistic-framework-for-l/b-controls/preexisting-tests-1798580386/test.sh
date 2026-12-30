#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"integration":false},"cases":[{"error":"startup or timeout"}]}' > results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if (cd /opt/rig && sha256sum -c /tests/clean.sha256); then
  timeout -k 3 560 python3 -IB /tests/grade.py "$tmp" || echo 'Verification failed'
fi

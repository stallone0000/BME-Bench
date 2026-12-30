#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
chmod 700 /tests /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"startup":false},"cases":[{"name":"startup","pass":false}]}' > /logs/verifier/results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 -IB grade.py "$work" || echo "verification failed"

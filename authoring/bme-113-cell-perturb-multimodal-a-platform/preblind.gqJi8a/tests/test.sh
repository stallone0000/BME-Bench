#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
stage=$(mktemp -d)
cleanup() { rm -rf -- "$stage"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
ulimit -c 0
if ! timeout -k 3 585 python3 -IB grade.py "$stage"; then
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"grader interruption","pass":false}]}' > /logs/verifier/results.json
    echo 0.0 > /logs/verifier/reward.txt
fi

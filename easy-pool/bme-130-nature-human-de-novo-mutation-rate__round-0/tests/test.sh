#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' >/logs/verifier/reward.txt
printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"passed":false,"name":"startup"}]}\n' >/logs/verifier/results.json
tmp=$(mktemp -d)
mode=$(stat -c %a /tests)
cleanup() {
    chmod "$mode" /tests
    rm -rf -- "$tmp"
}
trap cleanup EXIT
chmod 700 /tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tests
python3 -EBs grade.py "$tmp"

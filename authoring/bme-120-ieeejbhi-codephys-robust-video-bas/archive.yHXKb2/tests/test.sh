#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
fallback() {
    echo 0.0 > reward.txt
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > results.json
}
fallback
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if ! timeout -k 3 560 python3 -IB /tests/grade.py "$tmp"; then fallback; fi

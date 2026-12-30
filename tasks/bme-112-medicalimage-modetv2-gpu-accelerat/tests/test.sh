#!/bin/bash
set -eu
mkdir -p /logs/verifier
fallback() {
    echo 0.0 > /logs/verifier/reward.txt
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"execution","passed":false}]}' > /logs/verifier/results.json
}
fallback
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout -k 5 575 python3 -IB /tests/grade.py "$tmp" || fallback

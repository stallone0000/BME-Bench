#!/bin/bash
set -eu
mkdir -p /logs/verifier
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fallback() {
    echo 0.0 >/logs/verifier/reward.txt
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"passed":0}},"cases":[{"name":"execution","passed":false}]}' >/logs/verifier/results.json
}
fallback
cd /tests
timeout -k 3 880 python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import grade' "$tmp" || fallback

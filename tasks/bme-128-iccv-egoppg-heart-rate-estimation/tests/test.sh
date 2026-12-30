#!/bin/bash
set -eu
cd /
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"timeout or process failure","pass":false}]}' >/logs/verifier/results.json
scratch=$(mktemp -d)
cleanup() { rm -rf -- "$scratch"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
chmod 711 "$scratch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 3 540 python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import grade' "$scratch" || true

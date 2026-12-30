#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"harness":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"harness","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
chmod 700 /tests /logs/verifier
cd /tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 3 585 python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import verify' "$tmp" || exit 0

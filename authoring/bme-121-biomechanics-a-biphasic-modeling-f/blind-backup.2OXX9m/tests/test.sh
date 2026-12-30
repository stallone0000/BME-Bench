#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"harness":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"harness","pass":false}]}' >results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
chmod 700 /tests /logs/verifier
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -c 0
timeout -k 5 575 python3 -IB /tests/grade.py "$tmp" || exit 0

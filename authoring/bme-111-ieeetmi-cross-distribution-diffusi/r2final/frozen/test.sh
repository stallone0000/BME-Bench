#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"startup":false},"cases":[{"name":"startup","pass":false}]}' >results.json
tmp=$(mktemp -d)
cleanup(){ chmod 755 /logs/verifier; rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
cd "$tmp"
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" timeout -k 3 585 python3 -IB /tests/watch.py || true

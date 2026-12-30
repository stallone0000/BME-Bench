#!/bin/bash
set -eu
export PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runner":false},"cases":[{"name":"runner","pass":false}]}' > /logs/verifier/results.json
tmp=$(mktemp -d /tmp/check.XXXXXXXX)
cleanup(){ rm -rf -- "$tmp"; }
trap cleanup EXIT
cd "$tmp"
python3 -I -B /tests/verify.py || exit 0

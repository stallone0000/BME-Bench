#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"setup":false},"cases":[{"name":"setup","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/env python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import grade; grade.main(sys.argv[1])' "$tmp" || echo 'Verification failed'

#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":12,"pass":0,"fail":12},"families":{},"cases":[],"error":"verifier setup"}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 -I -B -c 'import sys; sys.path.insert(0,"/tests"); import grade; grade.main(sys.argv[1])' "$tmp"

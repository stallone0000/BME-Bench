#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
fail() {
  echo 0.0 > reward.txt
  echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"infrastructure":false},"cases":[{"error":"incomplete verification"}]}' > results.json
}
fail
scratch=$(mktemp -d)
cleanup() { rm -rf -- "$scratch"; }
trap cleanup EXIT
export TMPDIR="$scratch" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
timeout -k 3 585 python3 -IB /tests/grade.py || fail

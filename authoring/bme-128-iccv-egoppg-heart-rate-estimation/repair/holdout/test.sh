#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
fail() {
  echo 0.0 >reward.txt
  printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"%s","passed":false}]}\n' "$1" >results.json
}
fail initialization
chmod 700 /tests /logs/verifier
tmp=$(mktemp -d)
cleanup() {
  rm -rf -- "$tmp"
}
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if ! timeout -k 3 540 python3 -IB /tests/guard.py "$tmp"; then
  fail timeout_or_guard
fi

#!/bin/bash
set -eu
mkdir -p /logs/verifier
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
cd /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
fail_closed() {
  echo 0.0 > /logs/verifier/reward.txt
  echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"execution","passed":false}]}' > /logs/verifier/results.json
}
fail_closed
timeout -k 4s 575s python3 -I -B /tests/verify.py "$work" || fail_closed

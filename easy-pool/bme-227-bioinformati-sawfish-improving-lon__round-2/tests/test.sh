#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme227_testsh.XXXXXX)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

if ! python3 /tests/verify_b.py; then
  if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"grader":{"pass":0,"fail":1,"total":1,"ok":false}},"cases":[{"family":"grader","name":"runner_crash","pass":false,"detail":"verify_b.py exited nonzero"}]}\n' > /logs/verifier/results.json
  fi
  if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
  fi
fi
exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

TMP_CLEANUP=""
cleanup() {
  if [ -n "$TMP_CLEANUP" ] && [ -e "$TMP_CLEANUP" ]; then
    rm -rf "$TMP_CLEANUP"
  fi
}
trap cleanup EXIT

python3 /tests/verifier.py || true

if [ ! -f /logs/verifier/reward.txt ]; then
  printf '0.0\n' > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
  printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"crash","name":"verifier_crash","passed":false,"detail":"verifier exited without writing results.json"}]}\n' > /logs/verifier/results.json
fi
exit 0

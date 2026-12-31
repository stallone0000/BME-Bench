#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK=""
cleanup() {
  if [[ -n "${TMP_WORK}" && -d "${TMP_WORK}" ]]; then
    rm -rf "${TMP_WORK}"
  fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Run the independent verifier with timeout strictly within Harbor's 600s budget
timeout -k 10 560 python3 /tests/verify.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
  echo "Verifier exited with status ${rc} or missing output files" >&2
  printf '0.0\n' > /logs/verifier/reward.txt
  if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_exec","family":"runtime","passed":false,"detail":"exit code %s"}]}\n' "$rc" > /logs/verifier/results.json
  fi
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK=""
cleanup() {
  if [ -n "${TMP_WORK:-}" ] && [ -d "${TMP_WORK}" ]; then
    rm -rf "${TMP_WORK}"
  fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grader.py
RC=$?

if [ "${RC}" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ]; then
  echo "0.0" > /logs/verifier/reward.txt
  if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_runtime":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"grader_runtime","name":"grader_exit","passed":false,"detail":"grader exited with code %s"}]}\n' "${RC}" > /logs/verifier/results.json
  fi
fi

exit 0

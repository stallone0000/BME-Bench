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

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

rm -f /logs/verifier/results.json /logs/verifier/reward.txt

set +e
timeout --signal=TERM --kill-after=10 580 python3 -B /tests/grade.py
RC=$?
set -e

if [[ ! -f /logs/verifier/results.json || ! -f /logs/verifier/reward.txt ]]; then
  REASON="grader_crash_rc_${RC}"
  if [[ "${RC}" -eq 124 || "${RC}" -eq 137 ]]; then
    REASON="timeout_580s"
  fi
  cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F0_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F0_runtime", "name": "verifier_execution", "pass": false, "details": {"reason": "${REASON}", "exit_code": ${RC}}}]
}
EOF
  printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

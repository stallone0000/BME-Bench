#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK=""
cleanup() {
  if [ -n "${TMP_WORK:-}" ] && [ -d "$TMP_WORK" ]; then
    rm -rf "$TMP_WORK"
  fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify_suite.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
  printf '0.0\n' > /logs/verifier/reward.txt
  cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "grader_crash", "name": "verify_suite_exit", "passed": false, "detail": "verify_suite exited with code ${rc} without writing outputs"}]
}
EOF
fi

exit 0

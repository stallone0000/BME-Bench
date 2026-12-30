#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
printf "0.0\n" > /logs/verifier/reward.txt

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK_DIR="$(mktemp -d /tmp/bme191_grader_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK_DIR" /tmp/bme191_eval_* 2>/dev/null || true
}
trap cleanup EXIT

timeout -k 10 540 python3 /tests/grader_main.py
RC=$?

if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "runtime", "name": "grader_exit", "passed": false, "details": {"exit_code": $RC}}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

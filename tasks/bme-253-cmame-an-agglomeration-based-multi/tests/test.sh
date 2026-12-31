#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_FLAG=""
cleanup() {
    if [ -n "${TMP_FLAG}" ] && [ -e "${TMP_FLAG}" ]; then
        rm -rf "${TMP_FLAG}" || true
    fi
}
trap cleanup EXIT

python3 /tests/grade.py
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F0_grader_crash": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "grader_crash", "family": "F0_grader_crash", "passed": false, "detail": "grade.py exited with rc=${RC} without writing outputs"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0

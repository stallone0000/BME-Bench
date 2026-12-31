#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

cleanup() {
    rm -rf /tmp/bme217_grade_* 2>/dev/null || true
}
trap cleanup EXIT

python3 -B /tests/grade.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_runtime": {"passed": false, "pass": 0, "total": 1}},
  "cases": [{"family": "grader_runtime", "name": "grader_exit", "passed": false, "detail": "Grader exited with code $rc"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0

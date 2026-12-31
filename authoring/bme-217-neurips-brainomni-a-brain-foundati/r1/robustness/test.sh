#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

cleanup() {
    rm -rf /tmp/bme_verify_* 2>/dev/null || true
}
trap cleanup EXIT

python3 /tests/grade.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_error", "name": "grader_crash", "passed": false, "detail": "grade.py exited with code ${rc}"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

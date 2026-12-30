#!/usr/bin/env bash
set -u

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

mkdir -p /logs/verifier

TMP_CLEANUP=""
cleanup() {
    if [ -n "${TMP_CLEANUP}" ] && [ -d "${TMP_CLEANUP}" ]; then
        chmod -R u+w "${TMP_CLEANUP}" 2>/dev/null || true
        rm -rf "${TMP_CLEANUP}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

set +e
python3 /tests/grade.py
rc=$?
set -e

if [ "${rc}" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_entrypoint", "family": "grader_crash", "passed": false, "detail": "grade.py exited with code ${rc}"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

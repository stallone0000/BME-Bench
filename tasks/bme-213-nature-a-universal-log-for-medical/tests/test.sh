#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK_DIR="$(mktemp -d /tmp/bme213-verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK_DIR"
}
trap cleanup EXIT

python3 /tests/grade.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "grader_runtime", "name": "grade_py_exit", "passed": false, "detail": "grade.py exited with code $rc without writing results.json"}]}
EOF
fi

exit 0

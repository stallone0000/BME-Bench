#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
    chmod 755 "$TESTS_DIR" 2>/dev/null || true
}
trap cleanup EXIT

set +e
python3 "$TESTS_DIR/grade.py"
RC=$?
set -e

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "grader_runtime", "name": "grader_exit", "status": "fail", "detail": "grade.py exited with code ${RC} without writing results.json"}]}
EOF
fi

exit 0

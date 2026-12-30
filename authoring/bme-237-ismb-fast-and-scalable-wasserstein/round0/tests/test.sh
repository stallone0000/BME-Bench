#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORKDIR="$(mktemp -d /tmp/bme237_verify_XXXXXX)"
cleanup() {
    if [ -d "$TMP_WORKDIR" ]; then
        chmod -R u+w "$TMP_WORKDIR" 2>/dev/null || true
        rm -rf "$TMP_WORKDIR" 2>/dev/null || true
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grade.py "$TMP_WORKDIR"
RC=$?

if [ "$RC" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "grader_error", "name": "grader_crash", "passed": false, "detail": "grade.py exited with rc=$RC"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0

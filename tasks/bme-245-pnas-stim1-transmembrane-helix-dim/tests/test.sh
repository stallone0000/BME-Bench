#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

python3 /tests/grade.py --workspace /workspace --out-dir "$LOG_DIR" --tmp-dir "$TMP_DIR"
RC=$?

if [ ! -f "$LOG_DIR/reward.txt" ]; then
    echo "0.0" > "$LOG_DIR/reward.txt"
fi
if [ ! -f "$LOG_DIR/results.json" ]; then
    printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "grader_error", "name": "missing_results", "passed": false, "detail": "grade.py exited with %d"}]}\n' "$RC" > "$LOG_DIR/results.json"
fi

exit 0

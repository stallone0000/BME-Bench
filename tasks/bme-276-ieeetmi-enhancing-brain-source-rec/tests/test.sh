#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d -t bme276_sh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

set +e
timeout -k 10 560 python3 /tests/verify_grader.py
RC=$?
set -e

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "grader_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "cases": [
    {"family": "grader_runtime", "name": "grader_completed", "passed": false, "detail": "grader exited with rc=${RC} without emitting results"}
  ]
}
EOF
    echo "0.0" > "$LOG_DIR/reward.txt"
fi

exit 0

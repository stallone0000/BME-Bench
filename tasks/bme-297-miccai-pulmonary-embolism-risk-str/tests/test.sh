#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
WORK_DIR="/workspace"
TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d /tmp/bme297_verify_XXXXXX)"

cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

# Run fresh isolated Python verification worker with 540 s budget
timeout -k 10 540 python3 "$TEST_DIR/verify_main.py" "$WORK_DIR" "$LOG_DIR"
STATUS=$?

if [ ! -f "$LOG_DIR/results.json" ] || [ ! -f "$LOG_DIR/reward.txt" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "worker_execution": {"passed": false, "total": 1, "pass": 0, "fail": 1}
  },
  "cases": [
    {"family": "worker_execution", "name": "worker_exit_status", "passed": false, "detail": "exit_code=${STATUS} (124=timeout, 137=oom_or_kill)"}
  ]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0

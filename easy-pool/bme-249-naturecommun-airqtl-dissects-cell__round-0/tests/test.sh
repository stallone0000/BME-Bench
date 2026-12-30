#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFY_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$LOG_DIR"

ORIG_TESTS_PERM="$(stat -c '%a' "$TESTS_DIR" 2>/dev/null || echo 755)"
cleanup() {
    chmod "$ORIG_TESTS_PERM" "$TESTS_DIR" 2>/dev/null || true
}
trap cleanup EXIT

# Prevent unprivileged worker (uid 65534) from inspecting hidden test scripts
chmod 700 "$TESTS_DIR" 2>/dev/null || true

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Run verifier with clean timeout safety; never crash without writing reward.txt + results.json
timeout --signal=TERM --kill-after=15 580s python3 -B "$TESTS_DIR/verify_suite.py"
RC=$?

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_wrapper": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_wrapper", "name": "runner_exit", "pass": false, "detail": "Verifier exited with code $RC without output"}]
}
EOF
    echo "0.0" > "$LOG_DIR/reward.txt"
fi

exit 0

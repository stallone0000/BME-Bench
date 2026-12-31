#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${BME_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

cleanup() {
    # Ensure no orphaned worker processes linger
    pkill -P $$ 2>/dev/null || true
}
trap cleanup EXIT

python3 /tests/verify.py
rc=$?

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    echo "0.0" > "$LOG_DIR/reward.txt"
    cat > "$LOG_DIR/results.json" <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"execution": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "execution", "name": "grader_fallback", "passed": false, "detail": {"exit_code": $rc}}], "reward": 0.0}
EOF
fi

exit 0

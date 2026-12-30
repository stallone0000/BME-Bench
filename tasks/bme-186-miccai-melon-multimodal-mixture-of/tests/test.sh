#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OMP_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/bme186_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

timeout --signal=TERM --kill-after=15 555 python3 /tests/hidden_bench.py
RC=$?

if [[ ! -s "$LOG_DIR/reward.txt" || ! -s "$LOG_DIR/results.json" ]]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_crash_or_timeout": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_exit", "family": "grader_crash_or_timeout", "passed": false, "details": {"exit_code": $RC}}],
  "reward": 0.0
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0

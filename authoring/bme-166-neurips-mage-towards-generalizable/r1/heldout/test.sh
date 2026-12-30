#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/reward.txt" "$LOG_DIR/results.json"
python3 "$TESTS_DIR/hidden_grader.py" >"$LOG_DIR/grader.stdout" 2>"$LOG_DIR/grader.stderr"
rc=$?
if [[ "$rc" != 0 || ! -s "$LOG_DIR/reward.txt" ]]; then
    echo "{\"reward\":0.0,\"exit_code\":$rc}" >"$LOG_DIR/results.json"
    printf '0.0\n' >"$LOG_DIR/reward.txt"
fi
exit 0

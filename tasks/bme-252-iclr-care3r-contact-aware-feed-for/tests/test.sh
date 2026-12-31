#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/bme-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export VERIFIER_LOG_DIR="$LOG_DIR"
export VERIFIER_WORKSPACE="${VERIFIER_WORKSPACE:-/workspace}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 -I "$SCRIPT_DIR/evaluate.py" 2>"$TMP_DIR/eval.stderr"; then
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        cat >"$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"fatal": {"passed": false, "error": "Evaluator process crashed or timed out"}},
  "cases": [{"name": "evaluator_process", "family": "fatal", "passed": false, "detail": "Non-zero exit"}]
}
EOF
        printf "0.0\n" >"$LOG_DIR/reward.txt"
    fi
fi

if [ ! -f "$LOG_DIR/reward.txt" ]; then
    printf "0.0\n" >"$LOG_DIR/reward.txt"
fi
exit 0

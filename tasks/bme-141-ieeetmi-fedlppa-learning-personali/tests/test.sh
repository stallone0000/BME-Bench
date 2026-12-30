#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="${VERIFY_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_VISIBLE_DEVICES=void

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$SCRIPT_DIR/verify.py"; then
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        printf '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"F0_fatal": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "F0_fatal", "name": "verifier_crash", "passed": false}]}\n' > "$LOG_DIR/results.json"
        printf '0.0\n' > "$LOG_DIR/reward.txt"
    fi
fi
exit 0

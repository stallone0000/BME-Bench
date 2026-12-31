#!/usr/bin/env bash
set -u -o pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        printf '0.0\n' > "$LOG_DIR/reward.txt"
    fi
    if [ ! -f "$LOG_DIR/results.json" ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"watchdog_or_crash","passed":false,"detail":"verifier did not produce results.json"}]}\n' > "$LOG_DIR/results.json"
    fi
}
trap cleanup EXIT

timeout --kill-after=15 1090 python3 "$SCRIPT_DIR/run_verifier.py"
rc=$?

if [ "$rc" -ne 0 ] && [ ! -f "$LOG_DIR/reward.txt" ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"verifier_exit","passed":false,"detail":"exit code %d"}]}\n' "$rc" > "$LOG_DIR/results.json"
    printf '0.0\n' > "$LOG_DIR/reward.txt"
fi

exit 0

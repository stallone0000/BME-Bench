#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

if ! python3 /tests/verify_bme188.py; then
    if [ ! -f "$LOG_DIR/results.json" ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"harness":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"harness","id":"verifier_crash","passed":false,"info":{"error":"verify_bme188.py exited non-zero"}}]}\n' > "$LOG_DIR/results.json"
    fi
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        printf '0.0\n' > "$LOG_DIR/reward.txt"
    fi
fi

exit 0

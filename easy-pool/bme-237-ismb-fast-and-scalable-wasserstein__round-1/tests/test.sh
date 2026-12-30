#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${BME_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d /tmp/bme237_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$SCRIPT_DIR/grader.py"; then
    if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
        printf '0.0\n' > "$LOG_DIR/reward.txt"
    fi
    if [[ ! -f "$LOG_DIR/results.json" ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_runtime","name":"grader_execution","passed":false,"detail":"grader exited abnormally"}]}\n' > "$LOG_DIR/results.json"
    fi
fi

exit 0

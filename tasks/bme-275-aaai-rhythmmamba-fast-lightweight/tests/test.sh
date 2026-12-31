#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d /tmp/bme275_testsh.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

python3 /tests/evaluate.py
rc=$?

if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
    echo "0.0" > "$LOG_DIR/reward.txt"
fi
if [[ ! -f "$LOG_DIR/results.json" ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_crash","family":"verifier_crash","passed":false,"detail":"evaluate.py exited with code %d"}]}\n' "$rc" > "$LOG_DIR/results.json"
fi
exit 0

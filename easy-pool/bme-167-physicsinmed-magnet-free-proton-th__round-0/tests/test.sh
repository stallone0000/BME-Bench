#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d /tmp/bme167_sh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$TEST_DIR/run_verifier.py"; then
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        printf '0.0\n' > "$LOG_DIR/reward.txt"
    fi
    if [ ! -f "$LOG_DIR/results.json" ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"harness_crash":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"harness_crash","name":"verifier_runtime","passed":false,"detail":"run_verifier.py exited non-zero"}]}\n' > "$LOG_DIR/results.json"
    fi
fi

exit 0

#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/results.json" "$LOG_DIR/reward.txt"

TMP_RUN_DIR="$(mktemp -d /tmp/bme280_test_XXXXXX)"
cleanup() {
  rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

export TMPDIR="$TMP_RUN_DIR"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! timeout -k 5 850 python3 "$SCRIPT_DIR/grader.py"; then
  if [ ! -f "$LOG_DIR/results.json" ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"grader":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"grader_crash","family":"grader","status":"fail"}]}\n' > "$LOG_DIR/results.json"
  fi
  printf '0.0\n' > "$LOG_DIR/reward.txt"
fi

if [ ! -f "$LOG_DIR/reward.txt" ]; then
  printf '0.0\n' > "$LOG_DIR/reward.txt"
fi

exit 0

#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d /tmp/bme197_verify.XXXXXX)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
python3 "$SCRIPT_DIR/verify_suite.py"
RC=$?
set -e

if [ "$RC" -ne 0 ] || [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
  printf '0.0\n' > "$LOG_DIR/reward.txt"
  if [ ! -f "$LOG_DIR/results.json" ]; then
    cat > "$LOG_DIR/results.json" <<JSON
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "verifier_exit", "passed": false, "details": {"exit_code": $RC}}]
}
JSON
  fi
fi

exit 0

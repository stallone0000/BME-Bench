#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_STAGE=""

cleanup() {
  if [ -n "$TMP_STAGE" ] && [ -d "$TMP_STAGE" ]; then
    rm -rf "$TMP_STAGE"
  fi
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/reward.txt" "$LOG_DIR/results.json"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout --signal=TERM --kill-after=15 540 \
  python3 "$TESTS_DIR/verify.py"
rc=$?

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
  reason="verifier exited with code ${rc} without writing outputs"
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    reason="verifier timed out (rc=${rc})"
  fi
  printf '0.0\n' > "$LOG_DIR/reward.txt"
  cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"passed": false, "pass": 0, "total": 1}},
  "cases": [{"family": "runtime", "name": "verifier_execution", "passed": false, "detail": "${reason}"}],
  "reward": 0.0
}
EOF
fi

exit 0

#!/usr/bin/env bash
set -u

LOG_DIR="${BME_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_RUN="$(mktemp -d /tmp/bme_verifier_run.XXXXXX)"
cleanup() {
  rm -rf "$TMP_RUN"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TMPDIR="$TMP_RUN"
export BME_LOG_DIR="$LOG_DIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$SCRIPT_DIR/b_verifier.py"; then
  cat >"$LOG_DIR/results.json" <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_runtime", "name": "harness_crash", "passed": false, "error": "verifier crashed"}]
}
EOF
  printf '0.0\n' >"$LOG_DIR/reward.txt"
fi

if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
  printf '0.0\n' >"$LOG_DIR/reward.txt"
fi
exit 0

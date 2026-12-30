#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="${BME_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_RUN_DIR="$(mktemp -d /tmp/bme212_verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$SCRIPT_DIR/verify.py"; then
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        cat > "$LOG_DIR/results.json" <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_exit", "family": "verifier_crash", "passed": false, "detail": "Verifier subprocess terminated abnormally"}]
}
EOF
        printf "0.0\n" > "$LOG_DIR/reward.txt"
    fi
fi

# Always exit 0 after writing reward.txt so Harbor reads the reward cleanly
exit 0

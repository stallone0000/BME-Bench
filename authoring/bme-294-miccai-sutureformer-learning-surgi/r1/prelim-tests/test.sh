#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$SCRIPT_DIR/verify.py"; then
    if [ ! -f "$LOG_DIR/results.json" ]; then
        cat > "$LOG_DIR/results.json" <<'EOF'
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "verifier.crash", "family": "verifier_runtime", "passed": false, "detail": "verify.py exited abnormally"}]
}
EOF
    fi
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        echo "0.0" > "$LOG_DIR/reward.txt"
    fi
fi

exit 0

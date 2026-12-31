#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TMP_RUN_DIR="$(mktemp -d /tmp/bme_test_XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
python3 "$SCRIPT_DIR/verify.py"
RC=$?
set -e

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    echo "0.0" > "$LOG_DIR/reward.txt"
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"integration": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_crash", "family": "integration", "pass": false, "detail": "verify.py exited with code ${RC} without writing results"}]
}
EOF
fi

exit 0

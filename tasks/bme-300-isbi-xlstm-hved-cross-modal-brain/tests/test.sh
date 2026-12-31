#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
WORKSPACE_DIR="${VERIFIER_WORKSPACE_DIR:-/workspace}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d /tmp/mri_grader_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

set +e
timeout -k 10 560 python3 "$SCRIPT_DIR/verifier.py" \
    --workspace "$WORKSPACE_DIR" \
    --logs-dir "$LOG_DIR" \
    --timeout 540
RC=$?
set -e

if [[ ! -f "$LOG_DIR/reward.txt" ]] || [[ ! -f "$LOG_DIR/results.json" ]]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "F01_integrity_and_antibypass": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "cases": [
    {"id": "grader_wrapper_fallback", "family": "F01_integrity_and_antibypass", "passed": false, "detail": "verifier exited with code ${RC} before writing outputs"}
  ]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0

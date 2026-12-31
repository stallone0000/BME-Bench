#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/bme-verify-XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export TMPDIR="$TMP_DIR"

python3 /tests/hidden_eval.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"harness_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "harness_crash", "name": "verifier_exit", "passed": false, "detail": "hidden_eval exited with code $rc"}]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0

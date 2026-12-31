#!/usr/bin/env bash
set -u

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

TMP_GUARD="$(mktemp -d /tmp/bme276_guard_XXXXXX)"
cleanup() {
    rm -rf "$TMP_GUARD" /tmp/bme276_stage_* /tmp/bme276_ipc_* 2>/dev/null || true
}
trap cleanup EXIT

timeout -k 10 560 python3 /tests/b_grader.py \
    --workspace /workspace \
    --tests-dir /tests \
    --out-dir "$OUT_DIR" \
    --worker-timeout 510
RC=$?

if [ ! -f "$OUT_DIR/results.json" ] || [ ! -f "$OUT_DIR/reward.txt" ]; then
    REASON="grader_failed_rc_${RC}"
    if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
        REASON="grader_timeout_560s"
    fi
    cat > "$OUT_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "F0_grader_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "cases": [
    {"id": "F0_grader_completed", "family": "F0_grader_execution", "pass": false, "detail": "${REASON}"}
  ]
}
EOF
    printf "0.0\n" > "$OUT_DIR/reward.txt"
fi

exit 0

#!/usr/bin/env bash
set -u

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

TMP_RUN="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_RUN"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout -k 10 550 python3 /tests/grade.py --out-dir "$OUT_DIR" --workspace /workspace
RC=$?

if [ ! -f "$OUT_DIR/reward.txt" ] || [ ! -f "$OUT_DIR/results.json" ]; then
    REASON="grader_exit_${RC}"
    if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
        REASON="internal_watchdog_timeout_550s"
    fi
    cat > "$OUT_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F7_pooled_and_resource_slas": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F7_pooled_and_resource_slas", "name": "verifier_watchdog", "passed": false, "detail": "${REASON}"}],
  "reward": 0.0
}
EOF
    echo "0.0" > "$OUT_DIR/reward.txt"
fi

exit 0

#!/usr/bin/env bash
set -u

LOGS_DIR="/logs/verifier"
mkdir -p "$LOGS_DIR"

STAGE_DIR="$(mktemp -d /tmp/bme131_verify.XXXXXX)"
cleanup() {
    chmod -R u+rwx "$STAGE_DIR" 2>/dev/null || true
    rm -rf "$STAGE_DIR" 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/run_verifier.py \
    --workspace /workspace \
    --logs "$LOGS_DIR" \
    --stage "$STAGE_DIR"
RC=$?

if [ ! -f "$LOGS_DIR/reward.txt" ] || [ ! -f "$LOGS_DIR/results.json" ]; then
    printf '0.0\n' > "$LOGS_DIR/reward.txt"
    printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {}, "cases": [{"family": "integrity_and_contract", "name": "verifier_crash", "pass": false, "detail": "run_verifier exited rc=%d"}]}\n' "$RC" > "$LOGS_DIR/results.json"
fi

exit 0

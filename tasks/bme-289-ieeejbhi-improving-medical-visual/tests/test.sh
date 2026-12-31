#!/usr/bin/env bash
set -uo pipefail

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

TMP_WORK="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export TMPDIR="$TMP_WORK"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

timeout -k 10 575 python3 /tests/run_verifier.py --workspace /workspace --out-dir "$OUT_DIR"
RC=$?

if [[ "$RC" -ne 0 || ! -f "$OUT_DIR/reward.txt" || ! -f "$OUT_DIR/results.json" ]]; then
    cat > "$OUT_DIR/results.json" <<EOF
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_execution": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_execution", "name": "inner_run", "passed": false, "detail": "verifier exited with code ${RC} before writing outputs"}]
}
EOF
    echo "0.0" > "$OUT_DIR/reward.txt"
fi

exit 0

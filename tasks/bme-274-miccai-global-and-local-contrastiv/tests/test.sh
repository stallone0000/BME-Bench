#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
export PYTHONHASHSEED=0

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

TMP_RUN_DIR="$(mktemp -d /tmp/bme274_testsh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

timeout -k 10 575 python3 /tests/b_verify.py --workspace /workspace --out-dir "$OUT_DIR"
RC=$?

if [[ ! -f "$OUT_DIR/results.json" || ! -f "$OUT_DIR/reward.txt" ]]; then
    cat > "$OUT_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "verifier_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "summary": {"exit_code": $RC},
  "cases": [
    {
      "family": "verifier_execution",
      "name": "outer_runner",
      "passed": false,
      "detail": "Verifier exited with code $RC before writing outputs (timeout or crash)",
      "metrics": {"exit_code": $RC}
    }
  ]
}
EOF
    printf "0.0\n" > "$OUT_DIR/reward.txt"
fi

exit 0

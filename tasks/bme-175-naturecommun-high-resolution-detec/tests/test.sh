#!/usr/bin/env bash
set -uo pipefail

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

WORKDIR="$(mktemp -d /tmp/bme175-verify.XXXXXX)"
cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

SUB_DIR="$WORKDIR/submission"
RUN_DIR="$WORKDIR/run"
mkdir -p "$SUB_DIR" "$RUN_DIR"

for f in pipeline.py preprocessing.py postprocessing.py; do
    if [ -f "/workspace/$f" ]; then
        cp -p "/workspace/$f" "$SUB_DIR/$f"
    fi
done

export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout 570 python3 -I /tests/verifier_main.py \
    --submission-dir "$SUB_DIR" \
    --work-dir "$RUN_DIR" \
    --out-dir "$OUT_DIR"
RC=$?

if [ ! -f "$OUT_DIR/results.json" ] || [ ! -f "$OUT_DIR/reward.txt" ]; then
    cat > "$OUT_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runtime_fatal": {"pass": 0, "fail": 1, "status": "fail"}},
  "cases": [{"family": "runtime_fatal", "name": "verifier_timeout_or_crash", "pass": false, "detail": "verifier exited with code $RC"}]
}
EOF
    printf "0.0\n" > "$OUT_DIR/reward.txt"
fi

exit 0

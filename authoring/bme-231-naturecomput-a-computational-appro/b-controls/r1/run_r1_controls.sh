#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/shared/benchmarks/bme-bench"
TASK="$ROOT/tasks/bme-231-naturecomput-a-computational-appro"
CTRL_ROOT="$ROOT/authoring/bme-231-naturecomput-a-computational-appro/b-controls/r1"
IMG="bmebench-b-bme-231-naturecomput-a-computational-appro:verify"

# Also stage r0_reconnected
mkdir -p "$CTRL_ROOT/ctrl7_r0_reconnected"
cp "$ROOT/authoring/bme-231-naturecomput-a-computational-appro/a-controls/r0_reconnected/column.py" "$CTRL_ROOT/ctrl7_r0_reconnected/column.py"
cp "$ROOT/authoring/bme-231-naturecomput-a-computational-appro/a-controls/r0_reconnected/network.py" "$CTRL_ROOT/ctrl7_r0_reconnected/network.py"

CONTROLS=(
  "ctrl1_nop"
  "ctrl2_standalone_bypass"
  "ctrl3_decoupled_static_naive"
  "ctrl4_strong_per_pair_huber_2step"
  "ctrl5_strong_joint_fixed_gain"
  "ctrl6_archived_r0_winner"
  "ctrl7_r0_reconnected"
)

ACTIVE_NAME=""
cleanup() {
  if [ -n "$ACTIVE_NAME" ]; then
    docker rm -f "$ACTIVE_NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

for c in "${CONTROLS[@]}"; do
  echo "============================================================"
  echo "Running control: $c"
  OUT_DIR="$CTRL_ROOT/results_$c"
  rm -rf "$OUT_DIR"
  mkdir -p "$OUT_DIR"
  ACTIVE_NAME="sql-b231-${c}-$$"
  docker run --rm --name "$ACTIVE_NAME" \
    --cpus=2 --memory=4096m --network none \
    -e OPENBLAS_NUM_THREADS=2 \
    -e OMP_NUM_THREADS=2 \
    -e MKL_NUM_THREADS=2 \
    -e TORCH_NUM_THREADS=2 \
    -v "$TASK/tests:/tests:ro" \
    -v "$CTRL_ROOT/$c/column.py:/tmp/sub_column.py:ro" \
    -v "$CTRL_ROOT/$c/network.py:/tmp/sub_network.py:ro" \
    -v "$OUT_DIR:/logs/verifier" \
    "$IMG" bash -c '
      cp /tmp/sub_column.py /workspace/column.py
      cp /tmp/sub_network.py /workspace/network.py
      /tests/test.sh
    '
  ACTIVE_NAME=""
  echo "Reward ($c): $(cat "$OUT_DIR/reward.txt")"
done

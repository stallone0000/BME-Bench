#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-326-miccai-heterogeneity-adaptive-diff"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-326-miccai-heterogeneity-adaptive-diff/b-controls"
IMG="bmebench-b-bme-326-miccai-heterogeneity-adaptive-diff:verify"

for ctrl in nop standalone_bypass decoupled_naive_pet strong_competent_baseline; do
    OUT_DIR="$CTRL_DIR/out-$ctrl"
    rm -rf "$OUT_DIR"
    mkdir -p "$OUT_DIR"
    echo "================ CONTROL: $ctrl ================"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR:/controls:ro" \
        -v "$OUT_DIR:/logs/verifier" \
        "$IMG" \
        bash -c "python3 /controls/apply_control.py $ctrl && bash /tests/test.sh"
    echo "reward.txt: $(cat "$OUT_DIR/reward.txt")"
done

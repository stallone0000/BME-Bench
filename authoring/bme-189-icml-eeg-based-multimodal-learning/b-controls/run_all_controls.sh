#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-189-icml-eeg-based-multimodal-learning"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-189-icml-eeg-based-multimodal-learning/b-controls"
IMG="bmebench-b-bme-189-icml-eeg-based-multimodal-learning:verify"

mkdir -p "$CTRL_DIR/results"

for mode in nop standalone_bypass decoupled_static single_track wave_only greedy reference; do
    echo "================ CONTROL: $mode ================"
    out_dir="$CTRL_DIR/results/$mode"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR:/bcontrols:ro" \
        -v "$out_dir:/logs/verifier" \
        "$IMG" \
        bash -c "python3 /bcontrols/apply_control.py $mode && /tests/test.sh"
    echo "Reward($mode): $(cat "$out_dir/reward.txt")"
done

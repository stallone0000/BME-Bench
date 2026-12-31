#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-250-icra-real-time-deformation-aware-c"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-250-icra-real-time-deformation-aware-c/b-controls"
IMG="bmebench-b-bme-250-icra-real-time-deformation-aware-c:verify"

run_one() {
    local name="$1"
    local oct_file="${2:-}"
    local ctrl_file="${3:-}"
    local out_dir="$CTRL_DIR/logs/$name"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"

    local extra_mounts=()
    if [[ -n "$oct_file" ]]; then
        extra_mounts+=(-v "$oct_file:/workspace/oct_point_cloud.py:ro")
    fi
    if [[ -n "$ctrl_file" ]]; then
        extra_mounts+=(-v "$ctrl_file:/workspace/ros_depth_control.py:ro")
    fi

    echo "=== Running control: $name ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$out_dir:/logs/verifier" \
        "${extra_mounts[@]}" \
        "$IMG" \
        bash /tests/test.sh
    echo "Reward ($name): $(cat "$out_dir/reward.txt")"
}

run_one "nop"
run_one "standalone_bypass" "$CTRL_DIR/standalone_bypass_oct.py" "$CTRL_DIR/standalone_bypass_ctrl.py"
run_one "decoupled_naive" "$CTRL_DIR/decoupled_naive_oct.py" "$CTRL_DIR/decoupled_naive_ctrl.py"
run_one "strong_competent_baseline" "$CTRL_DIR/strong_competent_oct.py" "$CTRL_DIR/strong_competent_ctrl.py"
run_one "strong_competent_v2" "$CTRL_DIR/strong_competent_oct.py" "$CTRL_DIR/strong_competent_v2_ctrl.py"

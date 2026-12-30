#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-207-bioinformati-megapx-fast-and-space"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-207-bioinformati-megapx-fast-and-space"
CTRL_DIR="$AUTH_DIR/b-controls"
IMG="bmebench-b-bme-207-bioinformati-megapx-fast-and-space:verify"

docker build -t "$IMG" "$TASK_DIR/environment"

run_one() {
    local name="$1"
    local mutate_src="$2"
    local hibf_src="$3"
    local log_dir="$CTRL_DIR/logs/$name"
    rm -rf "$log_dir"
    mkdir -p "$log_dir"
    echo "=== Running Control: $name ==="
    if [ "$name" = "ctrl1_nop" ]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$log_dir:/logs/verifier" \
            "$IMG" \
            bash /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$mutate_src:/tmp/cand_mutate.cpp:ro" \
            -v "$hibf_src:/tmp/cand_hibf.cpp:ro" \
            -v "$log_dir:/logs/verifier" \
            "$IMG" \
            bash -c 'cp /tmp/cand_mutate.cpp /workspace/src/mutate.cpp && cp /tmp/cand_hibf.cpp /workspace/src/hibf_util.cpp && bash /tests/test.sh'
    fi
    echo "Reward ($name): $(cat "$log_dir/reward.txt")"
}

run_one "ctrl1_nop" "" ""
run_one "ctrl2_standalone_bypass" "$CTRL_DIR/common_mutate.cpp" "$CTRL_DIR/ctrl2_bypass_hibf.cpp"
run_one "ctrl3_decoupled_static" "$CTRL_DIR/common_mutate.cpp" "$CTRL_DIR/ctrl3_decoupled_hibf.cpp"
run_one "ctrl4_strong_competent" "$CTRL_DIR/common_mutate.cpp" "$CTRL_DIR/ctrl4_strong_baseline_hibf.cpp"
run_one "ctrl5_super_strong_exact_support" "$CTRL_DIR/common_mutate.cpp" "$CTRL_DIR/ctrl5_super_strong_hibf.cpp"

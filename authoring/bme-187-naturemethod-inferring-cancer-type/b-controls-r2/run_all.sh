#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-187-naturemethod-inferring-cancer-type"
R2_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-187-naturemethod-inferring-cancer-type/b-controls-r2"
R1_WIN="/data/shared/benchmarks/bme-bench/authoring/bme-187-naturemethod-inferring-cancer-type/a-controls/r1_winner"
IMG="bmebench-b-bme-187-naturemethod-inferring-cancer-type:verify"

cp "$TASK_DIR/tests/pareto_enum.c" "$R2_DIR/pareto_enum.c"
mkdir -p "$R2_DIR/logs"

run_one() {
    local name="$1"
    local setup_cmd="$2"
    local log_dir="$R2_DIR/logs/$name"
    rm -rf "$log_dir"
    mkdir -p "$log_dir"
    echo "=== Running control: $name ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$R2_DIR:/ctrl:ro" \
        -v "$R1_WIN:/r1_winner:ro" \
        -v "$log_dir:/logs/verifier" \
        "$IMG" bash -c "$setup_cmd && /tests/test.sh"
    echo "  -> reward=$(cat "$log_dir/reward.txt")"
}

run_one "ctrl1_nop" "python3 /ctrl/install_ctrl.py ctrl1_nop"
run_one "ctrl2_standalone_bypass" "python3 /ctrl/install_ctrl.py ctrl2_standalone_bypass"
run_one "ctrl3_decoupled_no_temporal" "python3 /ctrl/install_ctrl.py ctrl3_decoupled_no_temporal"
run_one "ctrl4_strong_competent_baseline" "python3 /ctrl/install_ctrl.py ctrl4_strong_competent_baseline"
run_one "ctrl5_strong_competent_centroid" "python3 /ctrl/install_ctrl.py ctrl5_strong_competent_centroid"
run_one "ctrl6_r1_winner" "mkdir -p /tmp/r1w && cp -a /r1_winner/. /tmp/r1w/ && cd /tmp/r1w && bash install.sh"
run_one "ctrl7_strong_cohort_alloc_kl" "python3 /ctrl/install_ctrl.py ctrl7_strong_cohort_alloc_kl"

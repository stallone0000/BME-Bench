#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-231-naturecomput-a-computational-appro"
CTRL_ROOT="/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/b-controls/r2"
R1_WIN="/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/a-controls/r1_winner"
RES_DIR="$CTRL_ROOT/results"
IMG="bmebench-b-bme-231-naturecomput-a-computational-appro:verify"

mkdir -p "$RES_DIR"

run_one() {
    local name="$1"
    local src_dir="$2"
    local out_dir="$RES_DIR/$name"
    mkdir -p "$out_dir"
    local cname="sql-b231-${name}-$$"
    echo "=== Running control: $name ==="
    docker run --rm --name "$cname" --cpus=2 --memory=4096m --network none \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests_ro:ro" \
        -v "$src_dir:/sub_ro:ro" \
        -v "$out_dir:/out_logs" \
        "$IMG" bash -c '
            set -uo pipefail
            cp -r /tests_ro /tests
            chmod +x /tests/test.sh
            cp /sub_ro/column.py /workspace/column.py
            cp /sub_ro/network.py /workspace/network.py
            /tests/test.sh
            cp /logs/verifier/reward.txt /out_logs/reward.txt
            cp /logs/verifier/results.json /out_logs/results.json
        ' 2>&1 | tee "$out_dir/run.log"
    echo ">>> Control $name reward=$(cat "$out_dir/reward.txt")"
}

run_one "archived_r1_winner" "$R1_WIN"
run_one "standalone_bypass" "$CTRL_ROOT/submissions/standalone_bypass"
run_one "decoupled_no_ligand_bath" "$CTRL_ROOT/submissions/decoupled_no_ligand_bath"
run_one "strong_baseline_no_spatial_shrink" "$CTRL_ROOT/submissions/strong_baseline_no_spatial_shrink"
run_one "strong_baseline_l2_outliers" "$CTRL_ROOT/submissions/strong_baseline_l2_outliers"
run_one "strong_baseline_bundle_mean_perm" "$CTRL_ROOT/submissions/strong_baseline_bundle_mean_perm"

echo "=== ALL CONTROLS COMPLETE ==="

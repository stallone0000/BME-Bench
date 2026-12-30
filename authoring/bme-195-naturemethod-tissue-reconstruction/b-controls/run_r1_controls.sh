#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-195-naturemethod-tissue-reconstruction"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-195-naturemethod-tissue-reconstruction"
CTRL_DIR="$AUTH_DIR/b-controls"
IMG="bmebench-b-bme-195-naturemethod-tissue-reconstruction:verify"

run_one() {
    local name="$1"
    local model_dir="$2"
    local out_dir="$CTRL_DIR/out_r1_${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"

    echo "=== Running control: $name ==="
    if [ "$model_dir" = "NOP" ]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$out_dir:/logs/verifier" \
            "$IMG" bash /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$model_dir/self_attention.py:/workspace/models/self_attention.py:ro" \
            -v "$model_dir/model.py:/workspace/models/model.py:ro" \
            -v "$out_dir:/logs/verifier" \
            "$IMG" bash /tests/test.sh
    fi
    echo "  reward: $(cat "$out_dir/reward.txt")"
    python3 -c "import json; d=json.load(open('$out_dir/results.json')); print('  counts:', d['counts'], 'wall:', d.get('meta',{}).get('wall_sec')); print('  failed families:', [k for k,v in d['families'].items() if not v['passed']]); print('  pooled:', d.get('meta',{}).get('pooled_metrics'))"
}

run_one "c1_nop" "NOP"
run_one "c2_standalone_bypass" "$CTRL_DIR/r1_c2_standalone_bypass"
run_one "c3_decoupled_naive" "$CTRL_DIR/r1_c3_decoupled_naive"
run_one "c5_r0_archived_winner" "$AUTH_DIR/r0/models"
run_one "c4_strong_competent_baseline" "$CTRL_DIR/r1_c4_strong_competent_baseline"

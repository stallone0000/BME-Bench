#!/usr/bin/env bash
set -euo pipefail

BASE="/data/shared/benchmarks/bme-bench"
TASK="$BASE/tasks/bme-186-miccai-melon-multimodal-mixture-of"
AUTH="$BASE/authoring/bme-186-miccai-melon-multimodal-mixture-of"
CTRL="$AUTH/b-controls/r1"
IMG="bmebench-b-bme-186-miccai-melon-multimodal-mixture-of:verify"

run_one() {
    local name="$1"
    local model_src="$2"
    local prep_src="$3"
    local out_dir="$CTRL/out_${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"

    local mounts=(-v "$TASK/tests:/tests:ro" -v "$out_dir:/logs/verifier")
    if [[ -n "$model_src" ]]; then
        mounts+=(-v "$model_src:/workspace/model.py:ro")
    fi
    if [[ -n "$prep_src" ]]; then
        mounts+=(-v "$prep_src:/workspace/preprocess.py:ro")
    fi

    echo "=== Running control: $name ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        "${mounts[@]}" \
        "$IMG" bash /tests/test.sh

    echo "  reward=$(cat "$out_dir/reward.txt")"
}

run_one "ctrl1_nop" "" ""
run_one "ctrl2_bypass" "$CTRL/ctrl2_bypass_model.py" ""
run_one "ctrl3_naive" "$CTRL/shared_model.py" "$CTRL/ctrl3_naive_preprocess.py"
run_one "ctrl4_strong_competent" "$CTRL/shared_model.py" "$CTRL/ctrl4_strong_competent_preprocess.py"
run_one "ctrl5_strong_r1_decoupled" "$CTRL/shared_model.py" "$CTRL/ctrl5_strong_r1_decoupled_preprocess.py"
run_one "ctrl6_r0_winner" "$AUTH/a-controls/r0_winner/model.py" "$AUTH/a-controls/r0_winner/preprocess.py"

echo "=== ALL CONTROLS COMPLETED ==="

#!/usr/bin/env bash
set -euo pipefail

TASK_TESTS="/data/shared/benchmarks/bme-bench/tasks/bme-167-physicsinmed-magnet-free-proton-th/tests"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-167-physicsinmed-magnet-free-proton-th/b-controls"
IMG="bmebench-b-bme-167-physicsinmed-magnet-free-proton-th:verify"

mkdir -p "$CTRL_DIR/logs"

for mode in nop standalone_bypass decoupled_static strong_relax_round strong_kin_gate_range_joint strong_mean_beam_joint strong_10restart_cd_lbfgs blind_ref_joint; do
    echo "=== Running control: $mode ==="
    out_dir="$CTRL_DIR/logs/$mode"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    docker run --rm --cpus=2 --memory=4g \
        -v "$TASK_TESTS:/tests:ro" \
        -v "$CTRL_DIR:/bctrl:ro" \
        -v "$out_dir:/logs/verifier" \
        "$IMG" \
        bash -lc "python3 /bctrl/apply_control.py $mode && /tests/test.sh"
    echo "  -> reward=$(cat "$out_dir/reward.txt")"
done

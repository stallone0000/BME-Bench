#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-180-naturemachin-cardiac-health-assess"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-180-naturemachin-cardiac-health-assess/b-controls"
IMG="bmebench-b-bme-180-naturemachin-cardiac-health-assess:verify"

run_one() {
    local name="$1"
    local model_file="$2"
    local out_dir="$CTRL_DIR/out_${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    echo "=== Running control: ${name} ==="
    if [[ -n "$model_file" ]]; then
        docker run --rm --cpus=2 --memory=4g \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$model_file:/workspace/network/model.py:ro" \
            -v "$out_dir:/logs/verifier" \
            "$IMG" bash /tests/test.sh
    else
        docker run --rm --cpus=2 --memory=4g \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$out_dir:/logs/verifier" \
            "$IMG" bash /tests/test.sh
    fi
    echo "reward=$(cat "$out_dir/reward.txt")"
    python3 -c "
import json
d = json.load(open('$out_dir/results.json'))
print('counts:', d['counts'], 'runtime:', d.get('runtime_sec'), 'rss:', d.get('peak_rss_mib'))
print('pooled:', d.get('pooled_metrics'))
failed_fams = {k: v for k, v in d['families'].items() if v['fail'] > 0}
print('failed families:', len(failed_fams), list(failed_fams.keys()))
"
}

run_one "ctrl1_nop" ""
run_one "ctrl2_bypass" "$CTRL_DIR/ctrl2_bypass.py"
run_one "ctrl3_decoupled_ridge" "$CTRL_DIR/ctrl3_decoupled_ridge.py"
run_one "ctrl4_strong_competent" "$CTRL_DIR/ctrl4_strong_competent.py"

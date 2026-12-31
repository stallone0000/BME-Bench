#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-314-miccai-no-image-no-problem-end-to"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-314-miccai-no-image-no-problem-end-to/b-controls"
OUT_DIR="$CTRL_DIR/results"
IMG="bmebench-b-bme-314-miccai-no-image-no-problem-end-to:verify"

mkdir -p "$OUT_DIR"

run_one() {
    local name="$1"
    local enc="$2"
    local heads="$3"
    local log_dir="$OUT_DIR/$name"
    rm -rf "$log_dir"
    mkdir -p "$log_dir"

    local mounts=(-v "$TASK_DIR/tests:/tests:ro" -v "$log_dir:/logs/verifier")
    if [[ -n "$enc" ]]; then
        mounts+=(-v "$enc:/workspace/encoder.py:ro")
    fi
    if [[ -n "$heads" ]]; then
        mounts+=(-v "$heads:/workspace/heads.py:ro")
    fi

    echo "=== Running control: $name ==="
    docker run --rm --gpus all --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        "${mounts[@]}" \
        "$IMG" bash /tests/test.sh
    echo "Reward($name): $(cat "$log_dir/reward.txt")"
}

run_one "ctrl1_nop" "" ""
run_one "ctrl2_bypass" "$CTRL_DIR/ctrl2_encoder.py" "$CTRL_DIR/ctrl2_heads.py"
run_one "ctrl3_decoupled_naive" "$CTRL_DIR/ctrl3_encoder.py" "$CTRL_DIR/ctrl3_heads.py"
run_one "ctrl4_strong_competent_baseline" "$CTRL_DIR/ctrl4_encoder.py" "$CTRL_DIR/ctrl4_heads.py"
run_one "ctrl5_strong_parametric_elliptical" "$CTRL_DIR/ctrl5_encoder.py" "$CTRL_DIR/ctrl5_heads.py"

python3 - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
for name in ["ctrl1_nop", "ctrl2_bypass", "ctrl3_decoupled_naive", "ctrl4_strong_competent_baseline", "ctrl5_strong_parametric_elliptical"]:
    p = out_dir / name / "results.json"
    r = float((out_dir / name / "reward.txt").read_text().strip())
    d = json.loads(p.read_text())
    print(f"\n--- {name}: reward={r:.1f}, counts={d['counts']}, abort={d.get('abort_reason')} ---")
    if d.get("pooled_metrics"):
        for k, v in d["pooled_metrics"].items():
            lim = d["pooled_limits"][k]
            st = "PASS" if v <= lim else "FAIL"
            print(f"  pooled {k:20s}: {v:.5f}  (limit {lim:.5f}) [{st}]")
    if d.get("resources"):
        print("  resources:", d["resources"])
    failed_fams = {k: v for k, v in d["families"].items() if v["fail"] > 0}
    print("  failed_families:", failed_fams)
PY

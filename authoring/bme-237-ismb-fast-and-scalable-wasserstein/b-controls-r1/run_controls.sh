#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-237-ismb-fast-and-scalable-wasserstein"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-237-ismb-fast-and-scalable-wasserstein/b-controls"
IMG="bmebench-b-bme-237-ismb-fast-and-scalable-wasserstein:verify"

run_one() {
    local name="$1"
    local ot_file="$2"
    local out_dir="$CTRL_DIR/out_${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    echo "=== Running control: $name ==="
    if [ "$ot_file" = "STARTER" ]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$out_dir:/logs/verifier" \
            "$IMG" bash /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$ot_file:/workspace/panel/ot.py:ro" \
            -v "$out_dir:/logs/verifier" \
            "$IMG" bash /tests/test.sh
    fi
    python3 - "$name" "$out_dir" <<'PY'
import json, sys
from pathlib import Path
name, d = sys.argv[1], Path(sys.argv[2])
rew = (d / "reward.txt").read_text().strip()
res = json.loads((d / "results.json").read_text())
c = res["counts"]
meta = res.get("meta", {})
print(f"[{name}] reward={rew} pass={c['pass']}/{c['total']} fail={c['fail']} sub_sec={meta.get('subprocess_sec')} rss={meta.get('peak_rss_mib')}MiB")
pooled = meta.get("pooled")
if pooled:
    parts = [f"{k}={v['score']:.5f}({v['headroom_pct']:+.1f}%)" for k, v in pooled.items() if v]
    print("  POOLED:", " ".join(parts))
failed_fams = [f"{k}({v['fail']}/{v['total']})" for k, v in res["families"].items() if v["fail"] > 0]
print("  FAILED_FAMILIES:", ", ".join(failed_fams))
PY
}

run_one "nop" "STARTER"
run_one "standalone_bypass" "$CTRL_DIR/ctrl_standalone_bypass.py"
run_one "static_k0_hill" "$CTRL_DIR/ctrl_static_k0.py"
run_one "decoupled_det0_only" "$CTRL_DIR/ctrl_decoupled_det0.py"
run_one "strong_competent_baseline" "$CTRL_DIR/ctrl_strong_competent.py"

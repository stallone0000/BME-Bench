#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-293-miccai-scribbledose-scribble-guide"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-293-miccai-scribbledose-scribble-guide/b-controls"
OUT_DIR="$CTRL_DIR/out"
IMAGE="bmebench-b-bme-293-miccai-scribbledose-scribble-guide:verify"

mkdir -p "$OUT_DIR"
chmod +x "$CTRL_DIR"/apply_*.sh

run_one() {
    local name="$1"
    local script="$2"
    local logdir="$OUT_DIR/$name"
    rm -rf "$logdir"
    mkdir -p "$logdir"
    echo "=== Running wrong control: $name ==="
    if [ -z "$script" ]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$logdir:/logs/verifier" \
            "$IMAGE" bash /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "$TASK_DIR/tests:/tests:ro" \
            -v "$CTRL_DIR:/controls:ro" \
            -v "$logdir:/logs/verifier" \
            "$IMAGE" bash -c "bash /controls/$script && bash /tests/test.sh"
    fi
    python3 - <<PY
import json, pathlib
p = pathlib.Path("$logdir")
rew = (p / "reward.txt").read_text().strip()
res = json.loads((p / "results.json").read_text())
f13 = res.get("families", {}).get("F13_pooled_sla", {})
print(f"[$name] reward={rew} counts={res.get('counts')} elapsed={res.get('elapsed_sec')}s rss={res.get('peak_rss_mib')}MiB")
if f13.get("means"):
    print("  pooled:", {k: round(v, 4) for k, v in f13["means"].items()}, "checks:", f13.get("checks"))
reg_fail = [k for k, v in res.get("families", {}).items() if k.startswith("R") and not v.get("passed")]
print(f"  regimes_failed={len(reg_fail)}/12 f00={res.get('families', {}).get('F00_integrity_and_contract', {}).get('passed')}")
PY
}

run_one "01_nop" ""
run_one "02_standalone_bypass" "apply_standalone_bypass.sh"
run_one "03_decoupled_static" "apply_decoupled_static.sh"
run_one "04_strong_competent_baseline" "apply_strong_competent_baseline.sh"
run_one "05_strong_dose_weak_seg" "apply_strong_dose_weak_seg.sh"
run_one "06_strong_inverse_symmetric" "apply_strong_inverse_symmetric.sh"

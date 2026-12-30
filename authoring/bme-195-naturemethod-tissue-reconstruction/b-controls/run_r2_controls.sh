#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-195-naturemethod-tissue-reconstruction"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-195-naturemethod-tissue-reconstruction/b-controls"
R1_WINNER="/data/shared/benchmarks/bme-bench/authoring/bme-195-naturemethod-tissue-reconstruction/a-controls/r1_winner/models"
IMG="bmebench-b-bme-195-naturemethod-tissue-reconstruction:verify"

run_one() {
    local name="$1"
    local src_dir="$2"
    local out_dir="$CTRL_DIR/out_${name}"
    local cname="sql-b195-${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    docker rm -f "$cname" >/dev/null 2>&1 || true

    local mounts=(
        -v "$TASK_DIR/tests:/tests:ro"
        -v "$out_dir:/logs/verifier"
    )
    if [ -n "$src_dir" ]; then
        mounts+=(
            -v "$src_dir/self_attention.py:/workspace/models/self_attention.py:ro"
            -v "$src_dir/model.py:/workspace/models/model.py:ro"
        )
    fi

    echo "=== Running control: $name ==="
    docker run --rm --name "$cname" --cpus=2 --network=none \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        "${mounts[@]}" \
        "$IMG" bash /tests/test.sh

    echo "--- $name reward: $(cat "$out_dir/reward.txt") ---"
    python3 - "$out_dir/results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("counts:", d["counts"], "wall_sec:", d.get("meta", {}).get("wall_sec"), "rss:", d.get("meta", {}).get("combined_rss_mib"))
for fn, fv in d["families"].items():
    print(f"  family {fn}: pass={fv['pass']}/{fv['total']} passed={fv['passed']}")
if "pooled_metrics" in d.get("meta", {}):
    print("  pooled:", {k: round(v, 5) for k, v in d["meta"]["pooled_metrics"].items()})
PY
}

case "${1:-all}" in
    c1) run_one "r2_c1_nop" "" ;;
    c2) run_one "r2_c2_standalone_bypass" "$CTRL_DIR/r2_c2_standalone_bypass" ;;
    c3) run_one "r2_c3_decoupled_naive" "$CTRL_DIR/r2_c3_decoupled_naive" ;;
    c4) run_one "r2_c4_strong_competent_baseline" "$CTRL_DIR/r2_c4_strong_competent_baseline" ;;
    c5) run_one "r2_c5_r1_archived_winner" "$R1_WINNER" ;;
    fast)
        run_one "r2_c1_nop" ""
        run_one "r2_c2_standalone_bypass" "$CTRL_DIR/r2_c2_standalone_bypass"
        run_one "r2_c3_decoupled_naive" "$CTRL_DIR/r2_c3_decoupled_naive"
        ;;
    all)
        run_one "r2_c1_nop" ""
        run_one "r2_c2_standalone_bypass" "$CTRL_DIR/r2_c2_standalone_bypass"
        run_one "r2_c3_decoupled_naive" "$CTRL_DIR/r2_c3_decoupled_naive"
        run_one "r2_c4_strong_competent_baseline" "$CTRL_DIR/r2_c4_strong_competent_baseline"
        run_one "r2_c5_r1_archived_winner" "$R1_WINNER"
        ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
esac

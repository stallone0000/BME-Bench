#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-287-neurips-deft-disentanglement-enhan"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-287-neurips-deft-disentanglement-enhan"
CTRL_DIR="$AUTH_DIR/b-controls"
R0_DIR="$AUTH_DIR/a-controls/r0_winner"
IMAGE="bmebench-b-bme-287-neurips-deft-disentanglement-enhan:verify"

chmod +x "$CTRL_DIR"/*.sh
mkdir -p "$CTRL_DIR/logs"

for name in ctrl1_nop ctrl2_standalone_bypass ctrl3_decoupled_static ctrl4_strong_competent ctrl4b_smoothed_competent ctrl5_r0_winner; do
    echo "=== Running $name ==="
    out_dir="$CTRL_DIR/logs/$name"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    t0=$(date +%s)
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR:/ctrl_src:ro" \
        -v "$R0_DIR:/r0_winner:ro" \
        -v "$out_dir:/logs/verifier" \
        "$IMAGE" \
        bash -c "bash /ctrl_src/${name}.sh && bash /tests/test.sh"
    t1=$(date +%s)
    echo "[$name] elapsed=$((t1 - t0))s reward=$(cat "$out_dir/reward.txt")"
    python3 - "$out_dir/results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("  counts:", d["counts"])
for fam, info in d["families"].items():
    if not info["passed"]:
        print(f"  FAIL family {fam}: {info['pass']}/{info['total']}")
PY
done

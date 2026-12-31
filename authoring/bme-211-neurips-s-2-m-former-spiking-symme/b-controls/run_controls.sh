#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-211-neurips-s-2-m-former-spiking-symme"
CTRL_DIR="$AUTH_DIR/b-controls"
OUT_DIR="$CTRL_DIR/results"
IMG="bmebench-b-bme-211-neurips-s-2-m-former-spiking-symme:verify"
mkdir -p "$OUT_DIR"

run_one() {
    local name="$1"
    local script="$CTRL_DIR/${name}.sh"
    local res_dir="$OUT_DIR/$name"
    rm -rf "$res_dir"
    mkdir -p "$res_dir"
    echo "=== Running control: $name ==="
    docker run --rm --name "bmebench-b-211-${name}" --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$TASK_DIR/solution:/solution:ro" \
        -v "$AUTH_DIR/a-controls/r1_winner:/r1_winner:ro" \
        -v "$script:/ctrl.sh:ro" \
        -v "$res_dir:/logs/verifier" \
        "$IMG" bash -lc 'bash /ctrl.sh && bash /tests/test.sh'
    python3 - "$name" "$res_dir" <<'PY'
import json, sys
from pathlib import Path
name, res_dir = sys.argv[1], Path(sys.argv[2])
rew = (res_dir / "reward.txt").read_text().strip()
d = json.loads((res_dir / "results.json").read_text())
c = d["counts"]
fams_failed = [k for k, v in d["families"].items() if v["fail"] > 0]
print(f"  RESULT {name}: reward={rew} pass={c['pass']}/{c['total']} fail={c['fail']} failed_families={len(fams_failed)} ({', '.join(fams_failed[:6])})")
m = d.get("metrics", {}).get("Pooled")
if m:
    print("  POOLED:", " ".join(f"{k}={m[k]['value']:.4f}/{m[k]['limit']:.4f}({m[k]['headroom_pct']:+.1f}%)" for k in ['F','M','C','E','S','U']))
PY
}

for ctrl in 02_standalone_bypass 03_decoupled_static 04_r1_winner_replay 05_strong_competent_no_beta_d 06_oracle_restore_point_propagate; do
    run_one "$ctrl"
done

#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-136-ieeeacmtcbb-gpupairhmm-high-speed"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/b-controls/r1"
IMG="bmebench-b-bme-136-ieeeacmtcbb-gpupairhmm-high-speed:verify"

cleanup_img() {
    docker rmi -f "$IMG" >/dev/null 2>&1 || true
}
trap cleanup_img EXIT

echo "[1/3] Building verification image $IMG ..."
docker build -q -t "$IMG" "$TASK_DIR/environment"

run_ctrl() {
    local name="$1"
    local inc_file="$2"
    local use_oracle_kernels="$3"
    local out_dir="$CTRL_DIR/out_${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir/ws" "$out_dir/logs"
    cp "$TASK_DIR/environment/"* "$out_dir/ws/"

    python3 - "$out_dir/ws" "$TASK_DIR/solution" "$inc_file" "$use_oracle_kernels" << 'PY'
import re, sys
from pathlib import Path

ws = Path(sys.argv[1])
sol = Path(sys.argv[2])
inc = Path(sys.argv[3])
use_kern = (sys.argv[4] == "1")

def fill(path: Path, parts_list):
    it = iter(parts_list)
    def inj(m):
        return m[1] + Path(next(it)).read_text().rstrip() + "\n" + m[2]
    path.write_text(re.sub(r'(?ms)(^ *// BEGIN EDIT\n).*?(^ *// END EDIT)', inj, path.read_text()))

if use_kern:
    fill(ws / "pairhmm_kernels.cuh", [sol / "state.inc", sol / "join.inc"])
fill(ws / "tuningconfigs.hpp", [inc])
PY

    echo "[2/3] Running control '$name' inside container ..."
    docker run --rm --gpus all \
        -v "$out_dir/ws:/workspace" \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$out_dir/logs:/logs/verifier" \
        "$IMG" bash /tests/test.sh

    local rew
    rew="$(cat "$out_dir/logs/reward.txt")"
    echo ">>> Control '$name' reward=$rew"
}

run_ctrl "standalone_bypass" "$CTRL_DIR/ctrl_standalone_bypass.inc" "0"
run_ctrl "r0_decoupled_nocache" "$CTRL_DIR/ctrl_r0_nocache.inc" "1"
run_ctrl "strong_competent_cd_lru" "$CTRL_DIR/ctrl_cd_lru.inc" "1"
run_ctrl "strong_competent_valgated_nowarppack" "$CTRL_DIR/ctrl_cd_valgated_nowarppack.inc" "1"
run_ctrl "strong_competent_pure2hit" "$CTRL_DIR/ctrl_cd_pure2hit.inc" "1"

echo "[3/3] Summary of all controls:"
python3 - "$CTRL_DIR" << 'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ["standalone_bypass", "r0_decoupled_nocache", "strong_competent_cd_lru",
             "strong_competent_valgated_nowarppack", "strong_competent_pure2hit"]:
    res = json.loads((root / f"out_{name}/logs/results.json").read_text())
    rew = (root / f"out_{name}/logs/reward.txt").read_text().strip()
    failed_fams = [k for k, v in res["families"].items() if v["status"] != "pass"]
    pooled = next((c["detail"].get("metrics") for c in res["cases"] if c["family"] == "F18_pooled_suite_slas"), None)
    pstr = ""
    if pooled:
        pstr = " | POOL: " + " ".join(f"{k}={v['value']:.4f}({'OK' if v['pass'] else 'FAIL'})" for k, v in pooled.items())
    print(f"  {name:38s} reward={rew} counts={res['counts']} failed_fams={len(failed_fams)}{pstr}")
PY

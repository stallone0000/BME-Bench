#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-255-neurips-from-articulated-kinematic"
R1_DIR="$AUTH_DIR/b-controls/r1"
RES_DIR="$R1_DIR/results"
mkdir -p "$RES_DIR"

docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  -v "$TASK_DIR/tests:/src_tests:ro" \
  -v "$TASK_DIR/solution:/sol:ro" \
  -v "$AUTH_DIR/a-controls/strong_competent_baseline:/scb:ro" \
  -v "$AUTH_DIR/a-controls/r0_winner:/r0:ro" \
  -v "$R1_DIR:/ctrls:ro" \
  -v "$RES_DIR:/out_res" \
  bmebench-b-bme-255-neurips-from-articulated-kinematic:verify bash -c '
set -u
cp -r /src_tests /tests && chmod +x /tests/test.sh
cp /workspace/action_utils.py /tmp/orig_action_utils.py

run_case() {
  local name="$1"
  echo "================ $name ================"
  rm -rf /logs/verifier/*
  /tests/test.sh
  cp /logs/verifier/results.json "/out_res/${name}.json"
  cp /logs/verifier/reward.txt "/out_res/${name}.reward"
  python3 -c "
import json
d = json.load(open(\"/logs/verifier/results.json\"))
print(\"Reward:\", d[\"reward\"], \"Counts:\", d[\"counts\"], \"Elapsed:\", d[\"runtime\"][\"elapsed_sec\"], \"RSS_MiB:\", round(d[\"runtime\"][\"peak_rss_kib\"]/1024.0, 1))
print(\"Failed families:\", [k for k, v in d[\"families\"].items() if not v[\"passed\"]])
pc = {\"part\": 0.0151, \"depth_mm\": 0.1065, \"joint_rad\": 0.00536, \"velocity\": 0.00256, \"acceleration\": 0.00115}
rc = {\"part\": 0.01795, \"depth_mm\": 0.118, \"joint_rad\": 0.00622, \"velocity\": 0.00304, \"acceleration\": 0.00139}
for k, v in d[\"metrics\"].items():
    c = pc if k == \"pooled\" else rc
    parts = [f\"{m}={v[m]:.5f}({(c[m]-v[m])/c[m]*100:+.1f}%)\" for m in pc]
    print(f\"  {k:24s}: \" + \"  \".join(parts))
"
}

reset_ws() {
  cp /tmp/orig_action_utils.py /workspace/action_utils.py
}

# 0. Oracle pre-check
reset_ws
python3 -c "m=\"# === TRACKING EXTENSION ===\\n\"; h=open(\"/workspace/action_utils.py\").read().split(m,1)[0]+m; open(\"/workspace/action_utils.py\",\"w\").write(h+open(\"/sol/tracker.py\").read())"
run_case "oracle_local"

# 1. Control 1: nop
reset_ws
run_case "ctrl1_nop"

# 2a. Control 2a: prefix tamper bypass
reset_ws
python3 /ctrls/ctrl2a_prefix_tamper.py
run_case "ctrl2a_prefix_tamper"

# 2b. Control 2b: encoder-only bypass
reset_ws
python3 /ctrls/ctrl2b_encoder_bypass.py
run_case "ctrl2b_encoder_bypass"

# 3. Control 3: decoupled naive
reset_ws
python3 /ctrls/ctrl3_decoupled_naive.py
run_case "ctrl3_decoupled_naive"

# 4a. Control 4a: Role B independent strong competent MAP baseline
reset_ws
python3 /ctrls/ctrl4_strong_competent.py
run_case "ctrl4a_independent_strong_map"

# 4b. Control 4b: strong banded smoother (shared jumps + separate lags, no queue delay / no joint M)
reset_ws
python3 -c "m=\"# === TRACKING EXTENSION ===\\n\"; h=open(\"/workspace/action_utils.py\").read().split(m,1)[0]+m; open(\"/workspace/action_utils.py\",\"w\").write(h+open(\"/scb/tracker.py\").read())"
run_case "ctrl4b_strong_banded_no_delay_M"

# 5. Control 5: single-mechanism ablation (no queue delay recovery)
reset_ws
python3 /ctrls/ctrl5_no_queue_delay.py
run_case "ctrl5_ablation_no_queue_delay"

# 6. Control 6: single-mechanism ablation (no distal coupling M)
reset_ws
python3 /ctrls/ctrl6_no_coupling_M.py
run_case "ctrl6_ablation_no_coupling_M"

# 7. Control 7: archived Round-0 winning strategy (gpt-6.2-sol medium)
reset_ws
python3 -c "m=b\"# === TRACKING EXTENSION ===\\n\"; h=open(\"/workspace/action_utils.py\",\"rb\").read().split(m,1)[0]+m; e=open(\"/r0/action_utils.py\",\"rb\").read().split(m,1)[1]; open(\"/workspace/action_utils.py\",\"wb\").write(h+e)"
run_case "ctrl7_r0_winner"
'

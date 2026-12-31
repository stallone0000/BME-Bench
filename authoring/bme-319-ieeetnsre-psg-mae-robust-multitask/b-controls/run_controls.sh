#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-319-ieeetnsre-psg-mae-robust-multitask"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-319-ieeetnsre-psg-mae-robust-multitask/b-controls"
IMG="bmebench-b-bme-319-ieeetnsre-psg-mae-robust-multitask:verify"
RES_DIR="${CTRL_DIR}/results"
mkdir -p "${RES_DIR}"

run_one() {
    local name="$1"
    local variant_py="$2"
    local out_dir="${RES_DIR}/${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running control: ${name} ==="
    docker run --rm --name "sql-bme319-${name}" --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${variant_py}:/workspace/model/PSG_Encoder.py:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMG}" bash /tests/test.sh
    python3 - "${name}" "${out_dir}/results.json" "${out_dir}/reward.txt" <<'PYEOF'
import json, pathlib, sys
name, res_p, rew_p = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
rew = rew_p.read_text().strip()
data = json.loads(res_p.read_text())
c = data["counts"]
pooled = data.get("pooled", {})
p_str = " ".join(f"{k}={v:.5f}" for k, v in pooled.items()) if pooled else "N/A"
print(f"[{name}] reward={rew} pass={c['pass']}/{c['total']} fail={c['fail']} elapsed={data.get('elapsed_sec')}s rss={data.get('peak_rss_mib')}MiB | {p_str}")
PYEOF
}

run_one "ctrl1_nop" "${CTRL_DIR}/variants/ctrl1_nop.py"
run_one "ctrl2_standalone_bypass" "${CTRL_DIR}/variants/ctrl2_standalone_bypass.py"
run_one "ctrl3_decoupled_static" "${CTRL_DIR}/variants/ctrl3_decoupled_static.py"
run_one "ctrl4a_strong_joint_unwhitened" "${CTRL_DIR}/variants/ctrl4a_strong_joint_unwhitened.py"
run_one "ctrl4b_strong_static_joint_whitened" "${CTRL_DIR}/variants/ctrl4b_strong_static_joint_whitened.py"
run_one "ctrl4c_strong_patch_adapt_wiener" "${CTRL_DIR}/variants/ctrl4c_strong_patch_adapt_wiener.py"
run_one "ctrl4d_strong_per_channel_whitened_smooth" "${CTRL_DIR}/variants/ctrl4d_strong_per_channel_whitened_smooth.py"

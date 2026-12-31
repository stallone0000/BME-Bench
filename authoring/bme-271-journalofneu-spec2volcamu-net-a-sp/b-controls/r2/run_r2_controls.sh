#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-271-journalofneu-spec2volcamu-net-a-sp"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-271-journalofneu-spec2volcamu-net-a-sp"
CTRL_DIR="${AUTH_DIR}/b-controls/r2"
OUT_DIR="${CTRL_DIR}/out"
IMG="bmebench-b-bme-271-journalofneu-spec2volcamu-net-a-sp:verify"

mkdir -p "${OUT_DIR}"

docker build -t "${IMG}" "${TASK_DIR}/environment"

run_one() {
    local name="$1"
    local model_file="$2"
    local log_dir="${OUT_DIR}/${name}"
    rm -rf "${log_dir}"
    mkdir -p "${log_dir}"
    echo "=== Running control: ${name} ==="
    timeout 660 docker run --rm --cpus=2 --memory=4g \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${model_file}:/workspace/model.py:ro" \
        -v "${log_dir}:/logs/verifier" \
        "${IMG}" bash /tests/test.sh
    echo "Reward(${name}): $(cat "${log_dir}/reward.txt")"
}

run_one "ctrl1_nop" "${CTRL_DIR}/ctrl1_nop.py"
run_one "ctrl2_standalone_bypass" "${CTRL_DIR}/ctrl2_standalone_bypass.py"
run_one "ctrl3_decoupled_naive" "${CTRL_DIR}/ctrl3_decoupled_naive.py"
run_one "ctrl4a_strong_no_vigilance" "${CTRL_DIR}/ctrl4a_strong_no_vigilance.py"
run_one "ctrl4b_strong_no_scale_interf" "${CTRL_DIR}/ctrl4b_strong_no_scale_interf.py"
run_one "ctrl5_r1_winner" "${AUTH_DIR}/a-controls/r1_winner/model.py"

echo "=== Summary ==="
python3 - <<'PY'
import json, glob, os
for p in sorted(glob.glob("/data/shared/benchmarks/bme-bench/authoring/bme-271-journalofneu-spec2volcamu-net-a-sp/b-controls/r2/out/*/results.json")):
    name = os.path.basename(os.path.dirname(p))
    d = json.load(open(p))
    c = d["counts"]
    pm = d["families"].get("F8_pooled_and_resource_sla", {}).get("metrics", {})
    mstr = " ".join(f"{k}={pm[k]:.4f}" for k in ("source","volume","structure","active","quiet") if k in pm)
    print(f"{name:32s} reward={d['reward']:.1f} pass={c['pass']:2d}/{c['total']:2d} fail={c['fail']:2d} sec={d.get('elapsed_sec',0):6.1f} {mstr}")
PY

docker rmi -f "${IMG}" || true

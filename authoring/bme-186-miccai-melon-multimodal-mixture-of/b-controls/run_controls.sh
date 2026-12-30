#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-186-miccai-melon-multimodal-mixture-of"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-186-miccai-melon-multimodal-mixture-of/b-controls"
IMG="bmebench-b-bme-186-miccai-melon-multimodal-mixture-of:verify"

run_ctrl() {
    local name="$1"
    local model_file="$2"
    local prep_file="$3"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"

    local mounts=(-v "${TASK_DIR}/tests:/tests:ro" -v "${out_dir}:/logs/verifier")
    if [ -n "${model_file}" ]; then
        mounts+=(-v "${model_file}:/workspace/model.py:ro")
    fi
    if [ -n "${prep_file}" ]; then
        mounts+=(-v "${prep_file}:/workspace/preprocess.py:ro")
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        "${mounts[@]}" \
        "${IMG}" bash /tests/test.sh

    python3 - "${name}" "${out_dir}" <<'PY'
import json, sys
name, out_dir = sys.argv[1], sys.argv[2]
with open(f"{out_dir}/reward.txt") as f:
    rew = f.read().strip()
with open(f"{out_dir}/results.json") as f:
    res = json.load(f)
print(f"[{name}] reward={rew} counts={res['counts']} elapsed={res.get('elapsed_sec')}s rss={res.get('peak_rss_mib')}MiB")
for fam, st in res.get("families", {}).items():
    print(f"   family {fam:36s}: {st['pass']}/{st['total']} pass")
for c in res.get("cases", []):
    if c["family"] == "aggregate_mean_ceilings":
        d = c["details"]
        if "mean" in d:
            print(f"   {c['name']:22s}: mean={d['mean']:.6g} (ceil={d['mean_ceiling']}) max={d['max_shift']:.6g} (ceil={d['individual_ceiling']}) pass={c['pass']}")
PY
}

run_ctrl "ctrl1_nop" "" ""
run_ctrl "ctrl2_bypass" "${CTRL_DIR}/ctrl2_bypass_model.py" ""
run_ctrl "ctrl3_naive" "${CTRL_DIR}/shared_valid_model.py" "${CTRL_DIR}/ctrl3_naive_preprocess.py"
run_ctrl "ctrl4_strong_baseline" "${CTRL_DIR}/shared_valid_model.py" "${CTRL_DIR}/ctrl4_strong_baseline_preprocess.py"
run_ctrl "ctrl5_pwconst_wiener" "${CTRL_DIR}/shared_valid_model.py" "${CTRL_DIR}/ctrl5_pwconst_wiener_preprocess.py"

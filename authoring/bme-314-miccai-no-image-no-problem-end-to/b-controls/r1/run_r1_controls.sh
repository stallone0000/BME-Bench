#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-314-miccai-no-image-no-problem-end-to"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-314-miccai-no-image-no-problem-end-to"
CTRL_DIR="${AUTH_DIR}/b-controls/r1"
RES_DIR="${CTRL_DIR}/results"
IMG="bmebench-b-bme-314-miccai-no-image-no-problem-end-to:verify"

mkdir -p "${RES_DIR}"

echo "[1/6] Building verification image ${IMG}..."
docker build -q -t "${IMG}" "${TASK_DIR}/environment"

run_ctrl() {
    local name="$1"
    local setup_cmd="$2"
    local out_dir="${RES_DIR}/${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running control: ${name} ==="
    docker run --rm --gpus all --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        -e PYTHONDONTWRITEBYTECODE=1 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}:/ctrl:ro" \
        -v "${AUTH_DIR}/a-controls/r0_winner:/r0_winner:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMG}" \
        bash -c "${setup_cmd} && bash /tests/test.sh" >/dev/null 2>&1 || true
    python3 -c "
import json
d = json.load(open('${out_dir}/results.json'))
r = open('${out_dir}/reward.txt').read().strip()
fams_fail = [k for k, v in d.get('families', {}).items() if not v.get('passed', True)]
print(f'  ${name:24s}: reward={r} counts={d[\"counts\"]} failed_families={len(fams_fail)} {fams_fail}')
s = d.get('summary', {})
if 'pooled_means' in s:
    pm = s['pooled_means']
    print(f'    pooled: cD={pm[\"cavity_dice_err\"]:.5f} mD={pm[\"myocardium_dice_err\"]:.5f} ph={pm[\"blood_wall_phase_mae\"]:.5f} dV={pm[\"slab_volume_change_mae\"]:.4f} kE={pm[\"missing_signal_rel_err\"]:.5f} mo={pm[\"paired_motion_loss\"]:.5f}')
"
}

run_ctrl "ctrl2a_tamper_bypass" "cp /ctrl/ctrl2a_tamper_encoder.py /workspace/encoder.py && cp /ctrl/ctrl2_heads.py /workspace/heads.py"
run_ctrl "ctrl2b_standalone_bypass" "sed -i '/^def encode(/,\$d' /workspace/encoder.py && cat /ctrl/ctrl2b_bypass_append.py >> /workspace/encoder.py && cp /ctrl/ctrl2_heads.py /workspace/heads.py"
run_ctrl "ctrl3_decoupled_naive" "sed -i '/^def encode(/,\$d' /workspace/encoder.py && cat /ctrl/ctrl3_naive_append.py >> /workspace/encoder.py && cp /ctrl/ctrl3_naive_heads.py /workspace/heads.py"
run_ctrl "ctrl4_strong_competent" "sed -i '/^def encode(/,\$d' /workspace/encoder.py && cat /ctrl/ctrl4_strong_append.py >> /workspace/encoder.py && cp /ctrl/ctrl4_strong_heads.py /workspace/heads.py"
run_ctrl "ctrl5_r0_winner" "cp /r0_winner/encoder.py /workspace/encoder.py && cp /r0_winner/heads.py /workspace/heads.py"

echo "All 5 custom wrong controls completed."

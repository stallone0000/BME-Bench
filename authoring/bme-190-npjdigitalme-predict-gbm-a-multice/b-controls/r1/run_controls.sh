#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-190-npjdigitalme-predict-gbm-a-multice"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-190-npjdigitalme-predict-gbm-a-multice/b-controls/r1"
IMG="bmebench-b-bme-190-npjdigitalme-predict-gbm-a-multice:verify"

run_one() {
    local name="$1"
    local reg_file="$2"
    local eval_file="$3"
    local log_dir="${CTRL_DIR}/logs/${name}"
    rm -rf "${log_dir}"
    mkdir -p "${log_dir}"

    local mounts=(-v "${TASK_DIR}/tests:/tests:ro" -v "${log_dir}:/logs/verifier")
    if [ -n "${reg_file}" ]; then
        mounts+=(-v "${reg_file}:/workspace/preprocessing/norm_ss_coregistration.py:ro")
    fi
    if [ -n "${eval_file}" ]; then
        mounts+=(-v "${eval_file}:/workspace/evaluation/evaluate.py:ro")
    fi

    echo "=== Running Control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        "${mounts[@]}" \
        "${IMG}" /tests/test.sh

    python3 -c "
import json
d = json.load(open('${log_dir}/results.json'))
r = open('${log_dir}/reward.txt').read().strip()
print(f'  reward={r} counts={d[\"counts\"]} elapsed={d.get(\"summary\",{}).get(\"elapsed_sec\")}s rss={d.get(\"summary\",{}).get(\"peak_rss_mib\")}MiB')
for fam, st in d['families'].items():
    print(f'    {fam:28s}: pass={st[\"pass\"]}/{st[\"total\"]} ok={st[\"passed\"]}')
ag = d.get('aggregates', {})
if ag:
    for sc in ['Pooled','Motion','Distortion','Resection','Compound']:
        if sc in ag:
            m = ag[sc]['means']; c = ag[sc]['ceilings']
            print(f'    {sc:10s}: disp={m[\"displacement_mm\"]:.4f}/{c[\"displacement_mm\"]} tgt={m[\"target_displacement_mm\"]:.4f}/{c[\"target_displacement_mm\"]} logJ={m[\"log_volume_change\"]:.4f}/{c[\"log_volume_change\"]} rec={m[\"recurrence_transport\"]:.4f}/{c[\"recurrence_transport\"]}')
"
}

R0_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-190-npjdigitalme-predict-gbm-a-multice/a-controls/r0_winner"

run_one "ctrl1_nop" "" ""
run_one "ctrl2_standalone_bypass" "${CTRL_DIR}/ctrl2_bypass/norm_ss_coregistration.py" "${CTRL_DIR}/ctrl2_bypass/evaluate.py"
run_one "ctrl3_decoupled_static" "${CTRL_DIR}/ctrl3_decoupled/norm_ss_coregistration.py" "${CTRL_DIR}/shared_evaluate.py"
run_one "ctrl4_strong_competent" "${CTRL_DIR}/ctrl4_strong/norm_ss_coregistration.py" "${CTRL_DIR}/shared_evaluate.py"
run_one "ctrl5_r0_winner" "${R0_DIR}/preprocessing/norm_ss_coregistration.py" "${R0_DIR}/evaluation/evaluate.py"

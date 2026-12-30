#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-195-naturemethod-tissue-reconstruction"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-195-naturemethod-tissue-reconstruction/b-controls"
IMG="bmebench-b-bme-195-naturemethod-tissue-reconstruction:verify"

run_ctrl() {
    local name="$1"
    local sa_file="$2"
    local mdl_file="$3"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"

    local mount_args=()
    if [ -n "${sa_file}" ]; then
        mount_args+=(-v "${sa_file}:/workspace/models/self_attention.py:ro")
    fi
    if [ -n "${mdl_file}" ]; then
        mount_args+=(-v "${mdl_file}:/workspace/models/model.py:ro")
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${mount_args[@]}" \
        "${IMG}" /tests/test.sh

    python3 -c "
import json
d = json.load(open('${out_dir}/results.json'))
rw = open('${out_dir}/reward.txt').read().strip()
print(f'  reward={rw}, counts={d[\"counts\"]}, meta={d.get(\"meta\", {})}')
failed_fams = {k: v for k, v in d['families'].items() if v['fail'] > 0}
passed_fams = [k for k, v in d['families'].items() if v['fail'] == 0]
print(f'  passed families ({len(passed_fams)}): {passed_fams}')
print(f'  failed families ({len(failed_fams)}): {list(failed_fams.keys())}')
for c in d['cases']:
    if c['family'] == 'POOLED_SLA' or (c['family'].startswith('F0') and not c['pass']):
        print(f'    [{c[\"family\"]}] {c[\"id\"]}: pass={c[\"pass\"]} details={c[\"details\"]}')
"
}

run_ctrl "c1_nop" "" ""
run_ctrl "c2_standalone_bypass" "${CTRL_DIR}/c2_standalone_bypass/self_attention.py" "${CTRL_DIR}/c2_standalone_bypass/model.py"
run_ctrl "c3_decoupled_naive" "${CTRL_DIR}/c3_decoupled_naive/self_attention.py" "${CTRL_DIR}/c3_decoupled_naive/model.py"
run_ctrl "c4_strong_competent_baseline" "${CTRL_DIR}/c4_strong_competent_baseline/self_attention.py" "${CTRL_DIR}/c4_strong_competent_baseline/model.py"

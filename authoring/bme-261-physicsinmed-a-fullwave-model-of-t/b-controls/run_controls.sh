#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-261-physicsinmed-a-fullwave-model-of-t"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-261-physicsinmed-a-fullwave-model-of-t/b-controls"
IMAGE="bmebench-b-bme-261-physicsinmed-a-fullwave-model-of-t:verify"

run_one() {
    local name="$1"
    local append_file="$2"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"

    local cmd="cp /workspace/relaxation_parameters.py /tmp/rp_orig.py"
    if [[ -n "${append_file}" ]]; then
        cmd="cat /ctrl/$(basename "${append_file}") >> /workspace/relaxation_parameters.py"
    else
        cmd="true"
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}:/ctrl:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMAGE}" \
        bash -c "${cmd} && /tests/test.sh"
    echo "Reward (${name}): $(cat "${out_dir}/reward.txt")"
}

run_one "ctrl1_nop" ""
run_one "ctrl2_standalone_bypass" "${CTRL_DIR}/ctrl2_standalone_bypass.py"
run_one "ctrl3_decoupled_static" "${CTRL_DIR}/ctrl3_decoupled_static.py"
run_one "ctrl4_strong_competent_baseline" "${CTRL_DIR}/ctrl4_strong_competent_baseline.py"
run_one "ctrl5_strong_tv_huber" "${CTRL_DIR}/ctrl5_strong_tv_huber.py"

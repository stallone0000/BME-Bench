#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-312-ieeetmi-patient-adaptive-echocardi"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-312-ieeetmi-patient-adaptive-echocardi"
IMG="bmebench-b-bme-312-ieeetmi-patient-adaptive-echocardi:verify"
LOG_ROOT="${AUTH_DIR}/b-controls/logs"
mkdir -p "${LOG_ROOT}"

run_one() {
    local name="$1"
    local sub_dir="$2"
    local out_dir="${LOG_ROOT}/${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running control: ${name} ==="
    if [[ "${sub_dir}" == "NOP" ]]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMG}" bash /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${sub_dir}/perception.py:/workspace/perception.py:ro" \
            -v "${sub_dir}/selection.py:/workspace/selection.py:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMG}" bash /tests/test.sh
    fi
    echo "Reward(${name}) = $(cat "${out_dir}/reward.txt")"
}

run_one "c1_nop" "NOP"
run_one "c2_standalone_bypass" "${AUTH_DIR}/b-controls/c2_standalone_bypass"
run_one "c3_decoupled_static" "${AUTH_DIR}/b-controls/c3_decoupled_static"
run_one "c4_strong_competent" "${AUTH_DIR}/b-controls/c4_strong_competent"
run_one "c5_r0_winner" "${AUTH_DIR}/a-controls/r0_winner"
run_one "c6_strong_nonrigid" "${AUTH_DIR}/a-controls/strong_competent_baseline"

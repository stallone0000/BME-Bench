#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-312-ieeetmi-patient-adaptive-echocardi"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-312-ieeetmi-patient-adaptive-echocardi/b-controls"
IMG="bmebench-b-bme-312-ieeetmi-patient-adaptive-echocardi:verify"

mkdir -p "${CTRL_DIR}/logs"

run_one() {
    local name="$1"
    local p_file="$2"
    local s_file="$3"
    local logdir="${CTRL_DIR}/logs/${name}"
    rm -rf "${logdir}"
    mkdir -p "${logdir}"

    local mounts=(-v "${TASK_DIR}/tests:/tests:ro" -v "${logdir}:/logs/verifier")
    if [[ -n "${p_file}" ]]; then
        mounts+=(-v "${p_file}:/workspace/perception.py:ro")
    fi
    if [[ -n "${s_file}" ]]; then
        mounts+=(-v "${s_file}:/workspace/selection.py:ro")
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        "${mounts[@]}" \
        "${IMG}" /tests/test.sh
    echo "  reward.txt = $(cat "${logdir}/reward.txt")"
}

run_one "c1_nop" "" ""
run_one "c2_standalone_bypass" "${CTRL_DIR}/c2_standalone_bypass/perception.py" "${CTRL_DIR}/c2_standalone_bypass/selection.py"
run_one "c3_static_decoupled" "${CTRL_DIR}/c3_static_decoupled/perception.py" "${CTRL_DIR}/c3_static_decoupled/selection.py"
run_one "c4_strong_competent_baseline" "${CTRL_DIR}/c4_strong_competent_baseline/perception.py" "${CTRL_DIR}/c4_strong_competent_baseline/selection.py"
run_one "c4b_affine_baseline" "${CTRL_DIR}/c4b_affine_baseline/perception.py" "${CTRL_DIR}/c4_strong_competent_baseline/selection.py"
run_one "c5_decoupled_selector_ablation" "${CTRL_DIR}/c5_decoupled_selector_ablation/perception.py" "${CTRL_DIR}/c5_decoupled_selector_ablation/selection.py"

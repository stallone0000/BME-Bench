#!/usr/bin/env bash
set -euo pipefail

IMG="bmebench-b-bme-161-iclr-se-diff-simulator-and-experie:verify"
TESTS="/data/shared/benchmarks/bme-bench/tasks/bme-161-iclr-se-diff-simulator-and-experie/tests"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-161-iclr-se-diff-simulator-and-experie/b-controls"
OUT_DIR="${CTRL_DIR}/outputs"
mkdir -p "${OUT_DIR}"

run_ctrl() {
    local name="$1"
    local cal_file="$2"
    local trn_file="$3"
    local log_dir="${OUT_DIR}/${name}"
    rm -rf "${log_dir}" && mkdir -p "${log_dir}"
    local mounts=("-v" "${TESTS}:/tests:ro" "-v" "${log_dir}:/logs/verifier")
    if [ -n "${cal_file}" ]; then
        mounts+=("-v" "${cal_file}:/workspace/utils/calibration.py:ro")
    fi
    if [ -n "${trn_file}" ]; then
        mounts+=("-v" "${trn_file}:/workspace/utils/simulator_trainer.py:ro")
    fi
    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 --memory=4g "${mounts[@]}" "${IMG}" bash /tests/test.sh
    echo "--- ${name} reward: $(cat "${log_dir}/reward.txt") ---"
}

run_ctrl "ctrl1_nop" "" ""
run_ctrl "ctrl2_standalone_bypass" "" "${CTRL_DIR}/ctrl2_bypass_trainer.py"
run_ctrl "ctrl3_decoupled_naive" "${CTRL_DIR}/ctrl3_decoupled_cal.py" "${CTRL_DIR}/trainer_exact.py"
run_ctrl "ctrl4a_strong_competent_ols_huber" "${CTRL_DIR}/ctrl4a_competent_ols_huber.py" "${CTRL_DIR}/trainer_exact.py"
run_ctrl "ctrl4b_strong_competent_ar1_huber" "${CTRL_DIR}/ctrl4b_competent_ar1_huber.py" "${CTRL_DIR}/trainer_exact.py"

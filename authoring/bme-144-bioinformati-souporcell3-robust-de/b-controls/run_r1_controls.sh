#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-144-bioinformati-souporcell3-robust-de"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-144-bioinformati-souporcell3-robust-de"
CTRL_DIR="${AUTH_DIR}/b-controls"
IMG="bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify"

run_one() {
    local name="$1"
    local cl_path="$2"
    local co_path="$3"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running control: ${name} ==="
    if [ "${cl_path}" = "NOP" ]; then
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    else
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${cl_path}:/workspace/cluster.py:ro" \
            -v "${co_path}:/workspace/consensus.py:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    fi
    echo "  -> reward=$(cat "${out_dir}/reward.txt")"
}

# Split combined.py into cluster.py and consensus.py copies for clean bind-mount
for d in r1_ctrl2_bypass r1_ctrl3_decoupled r1_ctrl4_strong_competent; do
    cp "${CTRL_DIR}/${d}/combined.py" "${CTRL_DIR}/${d}/cluster.py"
    cp "${CTRL_DIR}/${d}/combined.py" "${CTRL_DIR}/${d}/consensus.py"
done

run_one "r1_ctrl1_nop" "NOP" "NOP"
run_one "r1_ctrl2_bypass" "${CTRL_DIR}/r1_ctrl2_bypass/cluster.py" "${CTRL_DIR}/r1_ctrl2_bypass/consensus.py"
run_one "r1_ctrl3_decoupled" "${CTRL_DIR}/r1_ctrl3_decoupled/cluster.py" "${CTRL_DIR}/r1_ctrl3_decoupled/consensus.py"
run_one "r1_ctrl4_strong_competent" "${CTRL_DIR}/r1_ctrl4_strong_competent/cluster.py" "${CTRL_DIR}/r1_ctrl4_strong_competent/consensus.py"
run_one "r1_ctrl5_r0_winner" "${AUTH_DIR}/a-controls/r0_winner/cluster.py" "${AUTH_DIR}/a-controls/r0_winner/consensus.py"

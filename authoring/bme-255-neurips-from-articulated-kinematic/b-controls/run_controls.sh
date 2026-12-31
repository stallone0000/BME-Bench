#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-255-neurips-from-articulated-kinematic/b-controls"
SCRATCH_DIR="/home/shiqilong/.gemini/antigravity-cli/brain/01957165-95e1-4eec-8838-8750cfe6109d/scratch"
IMG="bmebench-b-bme-255-neurips-from-articulated-kinematic:verify"
RES_DIR="${CTRL_DIR}/results"
mkdir -p "${RES_DIR}"

run_one() {
    local name="$1"
    local ext_file="$2"
    local tmp_dir
    tmp_dir="$(mktemp -d /tmp/bme255_ctrl.XXXXXX)"
    local out_dir="${RES_DIR}/${name}"
    mkdir -p "${out_dir}"

    if [[ "${ext_file}" == "NOP" ]]; then
        cp "${TASK_DIR}/environment/action_utils.py" "${tmp_dir}/action_utils.py"
    else
        python3 - "${TASK_DIR}/environment/action_utils.py" "${ext_file}" "${tmp_dir}/action_utils.py" <<'PY'
import sys
base = open(sys.argv[1], "rb").read()
marker = b"# === TRACKING EXTENSION ==="
prefix = base[: base.index(marker) + len(marker)] + b"\n"
ext = open(sys.argv[2], "rb").read()
open(sys.argv[3], "wb").write(prefix + ext)
PY
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${tmp_dir}/action_utils.py:/workspace/action_utils.py:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMG}" bash /tests/test.sh
    echo "Reward (${name}): $(cat "${out_dir}/reward.txt")"
    rm -rf "${tmp_dir}"
}

run_one "ctrl1_nop" "NOP"
run_one "ctrl2_standalone_bypass" "${CTRL_DIR}/ctrl2_standalone_bypass.py"
run_one "ctrl3_decoupled_naive" "${CTRL_DIR}/ctrl3_decoupled_naive.py"
run_one "ctrl4_strong_competent" "${CTRL_DIR}/ctrl4_strong_competent.py"
run_one "blind_map_ref" "${SCRATCH_DIR}/independent_map_ref.py"

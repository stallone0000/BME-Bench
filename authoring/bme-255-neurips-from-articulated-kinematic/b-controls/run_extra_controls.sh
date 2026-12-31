#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-255-neurips-from-articulated-kinematic/b-controls"
SCRATCH_DIR="/home/shiqilong/.gemini/antigravity-cli/brain/01957165-95e1-4eec-8838-8750cfe6109d/scratch"
IMG="bmebench-b-bme-255-neurips-from-articulated-kinematic:verify"
RES_DIR="${CTRL_DIR}/results"

# Create ctrl5_no_jaw_swap and ctrl6_no_jump_model from independent_map_ref
python3 - "${SCRATCH_DIR}/independent_map_ref.py" "${CTRL_DIR}/ctrl5_no_jaw_swap.py" "${CTRL_DIR}/ctrl6_no_jump_model.py" <<'PY'
import sys
src = open(sys.argv[1]).read()
# Control 5: disable jaw-swap Viterbi block
c5 = src.replace("if outer >= 1 and T >= 2:", "if False and outer >= 1 and T >= 2:")
assert c5 != src
open(sys.argv[2], "w").write(c5)
# Control 6: disable shared-instant encoder jump block
c6 = src.replace("if outer >= 1 and T > 1:", "if False and outer >= 1 and T > 1:")
assert c6 != src
open(sys.argv[3], "w").write(c6)
PY

run_one() {
    local name="$1"
    local mode="$2"
    local ext_file="$3"
    local tmp_dir
    tmp_dir="$(mktemp -d /tmp/bme255_ctrl.XXXXXX)"
    local out_dir="${RES_DIR}/${name}"
    mkdir -p "${out_dir}"

    python3 - "${TASK_DIR}/environment/action_utils.py" "${ext_file}" "${tmp_dir}/action_utils.py" "${mode}" <<'PY'
import sys
base = open(sys.argv[1], "rb").read()
marker = b"# === TRACKING EXTENSION ==="
prefix = base[: base.index(marker) + len(marker)] + b"\n"
if sys.argv[4] == "tamper":
    prefix = prefix.replace(b"_VEL_UV_CLIP", b"_VEL_UV_CL1P", 1)
ext = open(sys.argv[2], "rb").read()
open(sys.argv[3], "wb").write(prefix + ext)
PY

    echo "=== Running extra control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${tmp_dir}/action_utils.py:/workspace/action_utils.py:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMG}" bash /tests/test.sh
    echo "Reward (${name}): $(cat "${out_dir}/reward.txt")"
    rm -rf "${tmp_dir}"
}

run_one "ctrl5_no_jaw_swap" "normal" "${CTRL_DIR}/ctrl5_no_jaw_swap.py"
run_one "ctrl6_no_jump_model" "normal" "${CTRL_DIR}/ctrl6_no_jump_model.py"
run_one "ctrl7_prefix_tamper" "tamper" "${SCRATCH_DIR}/independent_map_ref.py"

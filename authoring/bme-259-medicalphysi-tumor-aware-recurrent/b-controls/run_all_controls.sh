#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-259-medicalphysi-tumor-aware-recurrent"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-259-medicalphysi-tumor-aware-recurrent/b-controls"
IMG="bmebench-b-bme-259-medicalphysi-tumor-aware-recurrent:verify"

run_one() {
    local name="$1"
    local patch_file="$2"
    local extra_copy="$3"
    local out_dir="${CTRL_DIR}/${name}/logs"
    mkdir -p "${out_dir}"
    rm -f "${out_dir}/results.json" "${out_dir}/reward.txt"

    echo "=== Running wrong control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}:/controls:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMG}" bash -c "
set -euo pipefail
if [ -n '${patch_file}' ]; then
    python3 -c '
from pathlib import Path
p = Path(\"/workspace/networks.py\")
raw = p.read_bytes()
idx = raw.index(b\"    def refine\")
patch = Path(\"/controls/${patch_file}\").read_bytes()
p.write_bytes(raw[:idx] + patch)
'
fi
if [ -n '${extra_copy}' ]; then
    cp \"/controls/${extra_copy}\" /workspace/
fi
/tests/test.sh
"
    echo "--- ${name}: reward=$(cat "${out_dir}/reward.txt") ---"
}

run_one "nop" "" ""
run_one "standalone_bypass" "standalone_bypass/refine_patch.py" "standalone_bypass/register_external.py"
run_one "decoupled_static" "decoupled_static/refine_patch.py" ""
run_one "strong_competent_baseline" "strong_competent_baseline/refine_patch.py" ""

#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-246-icml-scalable-single-cell-gene-exp"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-246-icml-scalable-single-cell-gene-exp/b-controls"
LOG_ROOT="${CTRL_DIR}/logs"
IMAGE="bmebench-b-bme-246-icml-scalable-single-cell-gene-exp:verify"

mkdir -p "$LOG_ROOT"

run_one() {
    local name="$1"
    local mod="$2"
    local out_dir="${LOG_ROOT}/${name}"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    echo "================ CONTROL: ${name} ================"
    if [ "$mod" = "NOP" ]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${out_dir}:/logs/verifier" \
            "$IMAGE" bash /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${CTRL_DIR}:/bcontrols:ro" \
            -v "${out_dir}:/logs/verifier" \
            "$IMAGE" bash -c "
                cp /bcontrols/ctrl_*.py /workspace/ &&
                python3 -c '
p = \"/workspace/nnets.py\"
raw = open(p, \"rb\").read()
idx = raw.index(b\"    def reconstruct(\")
body = (
    b\"    def reconstruct(self, head, latent, genes, assay):\n\"
    b\"        from ${mod} import reconstruct_impl\n\"
    b\"        return reconstruct_impl(self, head, latent, genes, assay)\n\"
)
open(p, \"wb\").write(raw[:idx] + body)
' &&
                bash /tests/test.sh
            "
    fi
    echo "-> ${name} reward=$(cat "${out_dir}/reward.txt")"
}

run_one "01_nop" "NOP"
run_one "02_standalone_bypass" "ctrl_standalone_bypass"
run_one "03_decoupled_static" "ctrl_decoupled_static"
run_one "04_strong_competent_v2" "ctrl_strong_competent_v2"
run_one "05_strong_competent_v3" "ctrl_strong_competent_v3"
run_one "06_blind_ref_coupled" "ctrl_blind_ref_coupled"

#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-206-neurips-brainpro-process-condition"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-206-neurips-brainpro-process-condition/b-controls"
IMG="bmebench-b-bme-206-neurips-brainpro-process-condition:verify"

python3 "${CTRL_DIR}/build_controls.py"

for name in ctrl2_standalone_bypass ctrl3_decoupled_per_frame ctrl4_strong_competent_baseline ctrl5_round0_adapted; do
    echo "============================================================"
    echo "Running control: ${name}"
    echo "============================================================"
    OUT_LOG="${CTRL_DIR}/out_${name}"
    rm -rf "${OUT_LOG}" && mkdir -p "${OUT_LOG}"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}/${name}.py:/workspace/spatial.py:ro" \
        -v "${OUT_LOG}:/logs/verifier" \
        "${IMG}" bash /tests/test.sh
    echo "Reward (${name}): $(cat "${OUT_LOG}/reward.txt")"
done

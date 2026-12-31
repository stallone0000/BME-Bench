#!/usr/bin/env bash
set -euo pipefail

CTRL_NAME="$1"
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-286-physicsinmed-semi-supervised-learn"
CTRL_ROOT="/data/shared/benchmarks/bme-bench/authoring/bme-286-physicsinmed-semi-supervised-learn/b-controls"
LOG_OUT="${CTRL_ROOT}/logs/${CTRL_NAME}"
mkdir -p "${LOG_OUT}"
rm -f "${LOG_OUT}/results.json" "${LOG_OUT}/reward.txt"

MOUNTS=(
  -v "${TASK_DIR}/tests:/tests:ro"
  -v "${LOG_OUT}:/logs/verifier"
)

if [ "${CTRL_NAME}" != "ctrl1_nop" ]; then
  MOUNTS+=(
    -v "${CTRL_ROOT}/${CTRL_NAME}/data_load.py:/workspace/data_load.py:ro"
    -v "${CTRL_ROOT}/${CTRL_NAME}/model_load.py:/workspace/model_load.py:ro"
  )
fi

docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e OMP_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  -e TORCH_NUM_THREADS=2 \
  "${MOUNTS[@]}" \
  bmebench-b-bme-286-physicsinmed-semi-supervised-learn:verify \
  bash /tests/test.sh

#!/usr/bin/env bash
set -euo pipefail

NAME="$1"
MODEL_FILE="$2"
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-287-neurips-deft-disentanglement-enhan"
OUT_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-287-neurips-deft-disentanglement-enhan/b-controls/r2/logs/${NAME}"
mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}/reward.txt" "${OUT_DIR}/results.json"

docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e OMP_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  -e TORCH_NUM_THREADS=2 \
  -v "${TASK_DIR}/tests:/tests:ro" \
  -v "${MODEL_FILE}:/workspace/model.py:ro" \
  -v "${OUT_DIR}:/logs/verifier" \
  bmebench-b-bme-287-neurips-deft-disentanglement-enhan:verify \
  bash /tests/test.sh

echo "=== ${NAME}: reward=$(cat "${OUT_DIR}/reward.txt") ==="

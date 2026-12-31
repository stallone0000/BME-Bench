#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-208-neurips-spera-spherical-prior-eeg"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls-r2"
IMG="bmebench-b-bme-208-neurips-spera-spherical-prior-eeg:verify"

mkdir -p "${CTRL_DIR}/logs"

docker build -t "${IMG}" "${TASK_DIR}/environment"

for ctrl in \
  ctrl2_standalone_bypass \
  ctrl2b_dummy_forward_ignore_response \
  ctrl3_decoupled_nomem \
  ctrl4_strong_competent_hint \
  ctrl5_round1_winning_strategy \
  ctrl6_ultra_norail_nobeta_static
do
  echo "=== Running control: ${ctrl} ==="
  LOG_OUT="${CTRL_DIR}/logs/${ctrl}"
  rm -rf "${LOG_OUT}"
  mkdir -p "${LOG_OUT}"
  docker run --name "sql-b208-${ctrl}" --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "${TASK_DIR}/tests:/tests:ro" \
    -v "${CTRL_DIR}/${ctrl}/eeg:/workspace/eeg:ro" \
    -v "${LOG_OUT}:/logs/verifier" \
    "${IMG}" /tests/test.sh > "${LOG_OUT}/stdout.txt" 2>&1
  echo "  reward=$(cat "${LOG_OUT}/reward.txt")"
  cat "${LOG_OUT}/stdout.txt" | tail -n 8
done

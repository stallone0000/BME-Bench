#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-233-bioinformati-faster-inference-of-c"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-233-bioinformati-faster-inference-of-c/b-controls/r2"
OUT_DIR="${CTRL_DIR}/logs"
IMG="bmebench-b-bme-233-bioinformati-faster-inference-of-c:verify"

mkdir -p "${OUT_DIR}"

run_ctrl() {
  local name="$1"
  local mig="$2"
  local lift="$3"
  local log_sub="${OUT_DIR}/${name}"
  rm -rf "${log_sub}"
  mkdir -p "${log_sub}"
  echo "=== Running control: ${name} ==="
  if [[ "${mig}" == "NOP" ]]; then
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${TASK_DIR}/tests:/tests:ro" \
      -v "${log_sub}:/logs/verifier" \
      "${IMG}" /tests/test.sh
  else
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${TASK_DIR}/tests:/tests:ro" \
      -v "${mig}:/workspace/sfs/migration.py:ro" \
      -v "${lift}:/workspace/sfs/lift.py:ro" \
      -v "${log_sub}:/logs/verifier" \
      "${IMG}" /tests/test.sh
  fi
  echo "  -> reward=$(cat "${log_sub}/reward.txt")"
}

run_ctrl "c1_nop" "NOP" "NOP"
run_ctrl "c2_standalone_bypass" "${CTRL_DIR}/migration_bypass.py" "${CTRL_DIR}/lift_full_replay.py"
run_ctrl "c3_no_conservation" "${CTRL_DIR}/migration_exact.py" "${CTRL_DIR}/lift_no_conservation.py"
run_ctrl "c4_strong_single_interval" "${CTRL_DIR}/migration_exact.py" "${CTRL_DIR}/lift_strong_single_interval.py"
run_ctrl "c5_strong_myopic2" "${CTRL_DIR}/migration_exact.py" "${CTRL_DIR}/lift_strong_myopic2.py"
run_ctrl "c6_strong_inherited_only" "${CTRL_DIR}/migration_exact.py" "${CTRL_DIR}/lift_strong_inherited_only.py"
run_ctrl "blind_positive_check" "${CTRL_DIR}/migration_exact.py" "${CTRL_DIR}/lift_full_replay.py"

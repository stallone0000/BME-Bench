#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-187-naturemethod-inferring-cancer-type"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-187-naturemethod-inferring-cancer-type"
CTRL_DIR="${AUTH_DIR}/b-controls/r1"
LOG_BASE="${CTRL_DIR}/logs_v2"
IMG="bmebench-b-bme-187-naturemethod-inferring-cancer-type:verify"

mkdir -p "${LOG_BASE}"

run_one() {
  local name="$1"
  local setup_cmd="$2"
  local out_dir="${LOG_BASE}/${name}"
  rm -rf "${out_dir}"
  mkdir -p "${out_dir}"
  echo "=== Running control: ${name} ==="
  docker run --rm --name "bme187-b-${name}" --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "${TASK_DIR}/tests:/tests:ro" \
    -v "${CTRL_DIR}:/bctrl:ro" \
    -v "${AUTH_DIR}/a-controls:/acontrols:ro" \
    -v "${out_dir}:/logs/verifier" \
    "${IMG}" \
    bash -lc "${setup_cmd} && /tests/test.sh"
  echo "Control ${name} reward: $(cat "${out_dir}/reward.txt")"
}

run_one "ctrl1_nop" "true"
run_one "ctrl2_standalone_bypass" "python3 /bctrl/install_ctrl.py standalone_bypass"
run_one "ctrl3_topk_q" "python3 /bctrl/install_ctrl.py topk_q"
run_one "ctrl4_strong_kkt_t0" "python3 /bctrl/install_ctrl.py kkt_t0"
run_one "ctrl5_strong_kkt_indep" "python3 /bctrl/install_ctrl.py kkt_indep"
run_one "ctrl6_strong_kkt_eq12" "python3 /bctrl/install_ctrl.py kkt_eq12"
run_one "ctrl7_archived_r0_winner" "cp /acontrols/r0_winner/*.cpp /acontrols/r0_winner/*.py /workspace/"

#!/usr/bin/env bash
set -euo pipefail

TESTS="/data/shared/benchmarks/bme-bench/tasks/bme-223-naturecommun-cell-cycle-dependent/tests"
R2="/data/shared/benchmarks/bme-bench/authoring/bme-223-naturecommun-cell-cycle-dependent/b-controls/r2"
R1_WIN="/data/shared/benchmarks/bme-bench/authoring/bme-223-naturecommun-cell-cycle-dependent/a-controls/r1_winner/genome.cpp"
IMG="bmebench-b-bme-223-naturecommun-cell-cycle-dependent:verify"

run_one() {
  local name="$1"
  local mode="$2"
  local src="$3"
  local logdir="${R2}/logs_${name}"
  rm -rf "$logdir" && mkdir -p "$logdir"
  echo "=== Running control: ${name} ==="
  if [ "$mode" = "nop" ]; then
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${TESTS}:/tests:ro" -v "${logdir}:/logs/verifier" "$IMG" bash -c '/tests/test.sh'
  elif [ "$mode" = "main" ]; then
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${TESTS}:/tests:ro" -v "${src}:/tmp/cand_main.cpp:ro" -v "${logdir}:/logs/verifier" "$IMG" \
      bash -c 'cp /tmp/cand_main.cpp /workspace/main.cpp && /tests/test.sh'
  else
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${TESTS}:/tests:ro" -v "${src}:/tmp/cand_genome.cpp:ro" -v "${logdir}:/logs/verifier" "$IMG" \
      bash -c 'cp /tmp/cand_genome.cpp /workspace/genome.cpp && /tests/test.sh'
  fi
  python3 -c "
import json
rew = open('${logdir}/reward.txt').read().strip()
d = json.load(open('${logdir}/results.json'))
fails = [c['id'] for c in d.get('cases', []) if not c['pass']]
print(f'RESULT {(\"${name}\"):28s}: reward={rew} counts={d[\"counts\"]} failed={len(fails)} sample_fails={fails[:8]}')
"
}

run_one "ctrl1_nop" "nop" ""
run_one "ctrl2a_driver_bypass" "main" "${R2}/controls/ctrl2_bypass_main.cpp"
run_one "ctrl2b_prior_bypass" "genome" "${R2}/controls/ctrl2_prior_bypass.cpp"
run_one "ctrl3_no_fold_heal" "genome" "${R2}/controls/ctrl3_no_fold_heal.cpp"
run_one "ctrl4a_strong_map_H" "genome" "${R2}/controls/ctrl4a_strong_map_H.cpp"
run_one "ctrl4b_strong_no_psw" "genome" "${R2}/controls/ctrl4b_strong_no_phase_switch.cpp"
run_one "ctrl4c_strong_decoupled" "genome" "${R2}/controls/ctrl4c_strong_decoupled_pools.cpp"
run_one "ctrl5_r1_winner" "genome" "${R1_WIN}"

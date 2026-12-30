#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-185-iclr-controllable-sequence-editing"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-185-iclr-controllable-sequence-editing/b-controls"
IMG="bmebench-b-bme-185-iclr-controllable-sequence-editing:verify"

python3 "${CTRL_DIR}/make_controls.py"

run_one() {
  local name="$1"
  local model_file="$2"
  local log_out="${CTRL_DIR}/logs_${name}"
  rm -rf "${log_out}"
  mkdir -p "${log_out}"
  echo "=== Running control: ${name} ==="
  if [ "${model_file}" = "NONE" ]; then
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
      -v "${TASK_DIR}/tests:/tests:ro" \
      -v "${log_out}:/logs/verifier" \
      "${IMG}" /tests/test.sh
  else
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
      -v "${TASK_DIR}/tests:/tests:ro" \
      -v "${model_file}:/workspace/model.py:ro" \
      -v "${log_out}:/logs/verifier" \
      "${IMG}" /tests/test.sh
  fi
  python3 -c "
import json, pathlib
p = pathlib.Path('${log_out}/results.json')
r = pathlib.Path('${log_out}/reward.txt').read_text().strip()
d = json.loads(p.read_text())
print(f'  reward={r}, counts={d[\"counts\"]}, runtime={d.get(\"runtime_sec\")}s, rss={d.get(\"peak_rss_mib\")}MiB')
if d.get('pooled_metrics'):
    print('  pooled:', {k: round(v, 5) for k, v in d['pooled_metrics'].items()})
fams = {k: f\"{v['pass']}/{v['total']}\" for k, v in d.get('families', {}).items()}
print('  families:', fams)
"
}

run_one "nop" "NONE"
run_one "standalone_bypass" "${CTRL_DIR}/model_standalone_bypass.py"
run_one "decoupled_naive" "${CTRL_DIR}/model_decoupled_naive.py"
run_one "strong_continuous_gn" "${CTRL_DIR}/model_strong_continuous_gn.py"
run_one "strong_alternating_map" "${CTRL_DIR}/model_strong_alternating_map.py"
run_one "strong_1pass_linear_icm" "${CTRL_DIR}/model_strong_1pass_linear_icm.py"
run_one "independent_bayes_gibbs" "${CTRL_DIR}/model_independent_bayes_gibbs.py"

#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-220-bioinformati-protmamba-a-homology"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls"
OUT_DIR="${CTRL_DIR}/out"
IMG="bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

mkdir -p "${OUT_DIR}"

docker build -t "${IMG}" "${TASK_DIR}/environment"

run_one() {
  local name="$1"
  local pack_expr="$2"
  local comp_expr="$3"
  local log_dir="${OUT_DIR}/${name}"
  rm -rf "${log_dir}"
  mkdir -p "${log_dir}"

  echo "=== Running control: ${name} ==="
  docker run --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "${TASK_DIR}/tests:/tests:ro" \
    -v "${CTRL_DIR}:/controls:ro" \
    -v "${log_dir}:/logs/verifier" \
    "${IMG}" bash -lc "
      python3 - <<'PY'
import pathlib
fim = pathlib.Path('/workspace/core/fim.py')
mod = pathlib.Path('/workspace/core/modules.py')
ftxt = fim.read_text()
mtxt = mod.read_text()
ftxt = ftxt.replace('    raise NotImplementedError', '''    import sys
    if '/controls' not in sys.path:
        sys.path.insert(0, '/controls')
    ${pack_expr}''')
mtxt = mtxt.replace('    raise NotImplementedError', '''    import sys
    if '/controls' not in sys.path:
        sys.path.insert(0, '/controls')
    ${comp_expr}''')
fim.write_text(ftxt)
mod.write_text(mtxt)
PY
      /tests/test.sh
    "
  echo "Control ${name} reward: $(cat "${log_dir}/reward.txt")"
}

run_one "ctrl2_standalone_bypass" \
  "from ctrl2_bypass import pack_bypass; return pack_bypass(rows, spans)" \
  "from ctrl2_bypass import compress_bypass; return compress_bypass(ids, positions, key)"

run_one "ctrl3_naive_nearest_round" \
  "from controls import clean_pack_impl; return clean_pack_impl(rows, spans)" \
  "from controls import compress_naive; return compress_naive(ids, positions, key)"

run_one "ctrl4_decoupled_per_lane" \
  "from controls import clean_pack_impl; return clean_pack_impl(rows, spans)" \
  "from controls import compress_decoupled; return compress_decoupled(ids, positions, key)"

run_one "ctrl5_strong_competent_baseline" \
  "from controls import clean_pack_impl; return clean_pack_impl(rows, spans)" \
  "from controls import compress_strong_competent; return compress_strong_competent(ids, positions, key)"

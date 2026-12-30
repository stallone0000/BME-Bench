#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-203-naturemedici-clinical-usability-of"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-203-naturemedici-clinical-usability-of/b-controls/r1"
RES_DIR="${CTRL_DIR}/results"
IMG="bmebench-b-bme-203-naturemedici-clinical-usability-of:verify"

mkdir -p "${RES_DIR}"

# Compile ctrl5_search.so inside container for exact arm64 ABI match
docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  -v "${CTRL_DIR}:/ctrl" \
  "${IMG}" \
  g++ -O3 -shared -fPIC /ctrl/ctrl5_search.cpp -o /ctrl/ctrl5_search.so

run_one() {
    local name="$1"
    local frag="$2"
    local extra_so="${3:-}"
    local out_dir="${RES_DIR}/${name}"
    local work_tmp="$(mktemp -d /tmp/bctrl_${name}.XXXXXX)"
    trap 'rm -rf "${work_tmp}"' RETURN
    mkdir -p "${out_dir}"

    cp -a "${TASK_DIR}/environment/." "${work_tmp}/"
    python3 -c "
from pathlib import Path
base = Path('${TASK_DIR}/environment/att_mil.py').read_bytes()
marker = b'    # PANEL EXTENSION'
idx = base.index(marker) + len(marker)
frag = Path('${CTRL_DIR}/${frag}').read_bytes()
Path('${work_tmp}/att_mil.py').write_bytes(base[:idx] + b'\n' + frag)
"
    if [[ -n "${extra_so}" ]]; then
        cp "${CTRL_DIR}/${extra_so}" "${work_tmp}/"
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "${work_tmp}:/workspace" \
      -v "${TASK_DIR}/tests:/tests:ro" \
      -v "${out_dir}:/logs/verifier" \
      "${IMG}" \
      /tests/test.sh

    python3 -c "
import json
d = json.load(open('${out_dir}/results.json'))
r = open('${out_dir}/reward.txt').read().strip()
print('[${name}] reward=' + r + ' counts=' + str(d['counts']))
for k, v in d['families'].items():
    if v['fail'] > 0:
        print(f'   FAIL family {k}: {v}')
m = d.get('metrics', {})
if m.get('pooled', {}).get('values'):
    print('   pooled:', [round(x, 5) for x in m['pooled']['values']], 'limits:', m['pooled']['limits'])
for rn, rv in m.get('regimes', {}).items():
    if rv.get('safety'):
        print(f'   {rn} safety:', [round(x, 5) for x in rv['safety']], 'limits:', rv['limits'])
print(f'   elapsed={m.get(\"elapsed_sec\")}s rss={m.get(\"peak_rss_kib\", 0)/1048576:.3f}GiB')
"
    rm -rf "${work_tmp}"
    trap - RETURN
}

run_one "ctrl2_standalone_bypass" "ctrl2_standalone_bypass.frag"
run_one "ctrl3_decoupled_myopic" "ctrl3_decoupled_myopic.frag"
run_one "ctrl4_round0_8pattern" "ctrl4_round0_8pattern.frag"
run_one "ctrl5_strong_competent" "ctrl5_strong_competent.frag" "ctrl5_search.so"
run_one "ctrl6_audit_boundary_bug" "ctrl6_audit_boundary_bug.frag"

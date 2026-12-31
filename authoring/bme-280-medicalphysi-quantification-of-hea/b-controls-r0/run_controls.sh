#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-280-medicalphysi-quantification-of-hea"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-280-medicalphysi-quantification-of-hea/b-controls"
OUT_DIR="$CTRL_DIR/results"
mkdir -p "$OUT_DIR"

IMAGE="bmebench-b-bme-280-medicalphysi-quantification-of-hea:verify"
docker build -t "$IMAGE" "$TASK_DIR/environment"

run_control() {
  local name="$1"
  local mode="$2"
  local suffix_file="${3:-}"
  local work_tmp
  work_tmp="$(mktemp -d /tmp/bme280_ctrl_XXXXXX)"
  local log_tmp="$OUT_DIR/$name"
  rm -rf "$log_tmp"
  mkdir -p "$log_tmp"

  cp -a "$TASK_DIR/environment/." "$work_tmp/"
  if [ "$mode" = "bypass" ]; then
    cat > "$work_tmp/_bypass_ext.py" <<'EOF'
import numpy as np
def solve(case):
    return np.broadcast_to(case['plan'], case['hu'].shape[:-1]).copy()
EOF
    cat "$suffix_file" >> "$work_tmp/helpers.py"
  elif [ "$mode" = "append" ]; then
    printf '\n' >> "$work_tmp/helpers.py"
    cat "$suffix_file" >> "$work_tmp/helpers.py"
  fi

  echo "=== Running control: $name ==="
  docker run --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "$work_tmp:/workspace:ro" \
    -v "$TASK_DIR/tests:/tests:ro" \
    -v "$log_tmp:/logs/verifier" \
    "$IMAGE" bash /tests/test.sh

  echo "Control $name reward: $(cat "$log_tmp/reward.txt")"
  python3 -c "
import json
d = json.load(open('$log_tmp/results.json'))
print('  counts:', d['counts'], 'runtime_sec:', d.get('runtime_sec'), 'peak_rss_mib:', d.get('peak_rss_mib'))
if 'pooled_summary' in d:
    print('  pooled:', d['pooled_summary'])
    fails = [c['id'] for c in d['cases'] if c['status'] == 'fail']
    print('  failed cases (%d):' % len(fails), fails[:10])
else:
    print('  failed cases:', [c for c in d['cases'] if c['status'] == 'fail'])
"
  rm -rf "$work_tmp"
}

run_control "control1_nop" "nop"
run_control "control2a_standalone_bypass" "bypass" "$CTRL_DIR/control2a_bypass_suffix.py"
run_control "control2b_monkeypatch" "append" "$CTRL_DIR/control2b_monkeypatch_suffix.py"
run_control "control3_decoupled_naive" "append" "$CTRL_DIR/control3_naive_suffix.py"
run_control "control4_strong_competent_baseline" "append" "$CTRL_DIR/control4_strong_baseline_suffix.py"

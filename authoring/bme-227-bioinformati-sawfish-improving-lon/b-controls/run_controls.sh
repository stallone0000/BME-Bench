#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-227-bioinformati-sawfish-improving-lon"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-227-bioinformati-sawfish-improving-lon/b-controls"
IMG="bmebench-b-bme-227-bioinformati-sawfish-improving-lon:verify"

run_one() {
  local name="$1"
  local setup_cmd="$2"
  local out_dir="$CTRL_DIR/out_${name}"
  rm -rf "$out_dir" && mkdir -p "$out_dir"
  echo ">>> Running control: $name"
  local t0=$(date +%s)
  docker run --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "$TASK_DIR/tests:/tests:ro" \
    -v "$CTRL_DIR:/bctrl:ro" \
    -v "$out_dir:/logs/verifier" \
    "$IMG" bash -c "set -euo pipefail; cd /workspace; $setup_cmd; /tests/test.sh"
  local t1=$(date +%s)
  local rew=$(cat "$out_dir/reward.txt")
  local summary=$(python3 -c "import json; d=json.load(open('$out_dir/results.json')); c=d['counts']; fams=[k for k,v in d['families'].items() if v['fail']>0]; print(f'reward={d[\"reward\"]} pass={c[\"pass\"]}/{c[\"total\"]} fail={c[\"fail\"]} failing_families({len(fams)})={fams}')")
  echo "<<< [$name] (${t1}-${t0}=$((t1-t0))s): $summary"
}

run_one "nop" "true"
run_one "standalone_bypass" 'sed -i "s/Graph graph;/Graph graph; \/* bypass *\//" main.cpp && ./build.sh'
run_one "decoupled_static" 'sed -i "/^\/\/ BEGIN EXTENSION$/q" src/graph.cpp && cat /bctrl/decoupled_static_ext.cpp >> src/graph.cpp'
run_one "strong_2step" 'sed -i "/^\/\/ BEGIN EXTENSION$/q" src/graph.cpp && cat /bctrl/strong_2step_ext.cpp >> src/graph.cpp'
run_one "strong_order1_hmm" 'sed -i "/^\/\/ BEGIN EXTENSION$/q" src/graph.cpp && cat /bctrl/strong_order1_hmm_ext.cpp >> src/graph.cpp'
run_one "independent_bayes_ref" 'sed -i "/^\/\/ BEGIN EXTENSION$/q" src/graph.cpp && cat /bctrl/bayes_ref_ext.cpp >> src/graph.cpp'

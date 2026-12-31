#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-292-npjdigitalme-hierarchical-multi-ta"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-292-npjdigitalme-hierarchical-multi-ta/b-controls"
OUT_DIR="${CTRL_DIR}/results"
IMG="bmebench-b-bme-292-npjdigitalme-hierarchical-multi-ta:verify"

mkdir -p "$OUT_DIR"

docker build -t "$IMG" "$TASK_DIR/environment"

run_ctrl() {
    local name="$1"
    local setup_cmd="$2"
    local log_dir="${OUT_DIR}/${name}"
    rm -rf "$log_dir"
    mkdir -p "$log_dir"
    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}:/controls:ro" \
        -v "${log_dir}:/logs/verifier" \
        "$IMG" bash -c "${setup_cmd} && /tests/test.sh"
    echo "--- ${name} reward: $(cat "${log_dir}/reward.txt") ---"
}

# Control 1: nop (untouched starter)
run_ctrl "ctrl1_nop" "true"

# Control 2: standalone bypass (breaks upstream FoldStandardizer & HierarchyConsistencyLoss)
run_ctrl "ctrl2_standalone_bypass" "cp /controls/ctrl2_norm.py /workspace/normalization.py && cp /controls/ctrl2_losses.py /workspace/losses.py"

# Control 3: decoupled static mount + linear interp + bottom-up reconciliation
run_ctrl "ctrl3_decoupled_static" "python3 -c '
p1 = open(\"/workspace/normalization.py\").read()
p1 = p1.replace(\"        raise NotImplementedError\", \"        import sys; sys.path.insert(0, \\\"/controls\\\"); from ctrl3_methods import restore_impl; return restore_impl(self, stride, walk)\")
open(\"/workspace/normalization.py\", \"w\").write(p1)
p2 = open(\"/workspace/losses.py\").read()
p2 = p2.replace(\"        raise NotImplementedError\", \"        import sys; sys.path.insert(0, \\\"/controls\\\"); from ctrl3_methods import reconcile_impl; return reconcile_impl(self, heads)\")
open(\"/workspace/losses.py\", \"w\").write(p2)
'"

# Control 4: strong competent classical baseline
run_ctrl "ctrl4_strong_competent" "python3 -c '
p1 = open(\"/workspace/normalization.py\").read()
p1 = p1.replace(\"        raise NotImplementedError\", \"        import sys; sys.path.insert(0, \\\"/controls\\\"); from ctrl4_methods import restore_impl; return restore_impl(self, stride, walk)\")
open(\"/workspace/normalization.py\", \"w\").write(p1)
p2 = open(\"/workspace/losses.py\").read()
p2 = p2.replace(\"        raise NotImplementedError\", \"        import sys; sys.path.insert(0, \\\"/controls\\\"); from ctrl4_methods import reconcile_impl; return reconcile_impl(self, heads)\")
open(\"/workspace/losses.py\", \"w\").write(p2)
'"

echo "All 4 controls finished."

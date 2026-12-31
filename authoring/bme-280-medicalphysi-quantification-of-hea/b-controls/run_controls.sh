#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-280-medicalphysi-quantification-of-hea"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-280-medicalphysi-quantification-of-hea"
BC_DIR="$AUTH_DIR/b-controls"
RES_DIR="$BC_DIR/results"
IMG="bmebench-b-bme-280-medicalphysi-quantification-of-hea:verify"

mkdir -p "$RES_DIR"

run_one() {
    local name="$1"
    local setup_cmd="$2"
    local out_dir="$RES_DIR/$name"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    echo "=== Running control: $name ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$BC_DIR:/bc:ro" \
        -v "$AUTH_DIR/a-controls/r0_winner:/r0:ro" \
        -v "$out_dir:/logs/verifier" \
        "$IMG" bash -c "$setup_cmd && /tests/test.sh"
    echo "--- $name reward: $(cat "$out_dir/reward.txt") ---"
}

# Control 1: nop (untouched starter workspace)
run_one "control1_nop" "true"

# Control 2a: standalone bypass (creates sidecar file in /workspace and appends import)
run_one "control2a_standalone_bypass" \
    "printf 'def predict(c):\n    return c[\"plan\"][None].copy()\n' > /workspace/bypass_sidecar.py && cat /bc/r1_control2a_bypass_suffix.py >> /workspace/helpers.py"

# Control 2b: monkeypatch bypass (valid starter prefix, attempts runtime monkey-patching of helpers.measure)
run_one "control2b_monkeypatch_bypass" \
    "cat /bc/r1_control2b_monkeypatch_suffix.py >> /workspace/helpers.py"

# Control 3: decoupled / static / naive partial implementation
run_one "control3_decoupled_naive" \
    "cat /bc/r1_control3_decoupled_naive_suffix.py >> /workspace/helpers.py"

# Control 4: strong competent baseline (full classical 6-DOF pose + 2D mid-slab ring + PSF + inverse polygon + EWMA)
run_one "control4_strong_competent_baseline" \
    "cat /bc/r1_control4_strong_competent_baseline_suffix.py >> /workspace/helpers.py"

# Control 5: archived Round 0 winning strategy (mandatory Round >= 1 check)
run_one "control5_r0_winner" \
    "cat /r0/suffix.py >> /workspace/helpers.py"

echo "=== ALL 6 CONTROLS COMPLETE ==="

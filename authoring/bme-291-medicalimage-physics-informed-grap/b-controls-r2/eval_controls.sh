#!/usr/bin/env bash
set -euo pipefail

CTRL_ROOT="/data/shared/benchmarks/bme-bench/authoring/bme-291-medicalimage-physics-informed-grap/b-controls-r2"
TESTS_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-291-medicalimage-physics-informed-grap/tests"
OUT_ROOT="$CTRL_ROOT/results"
mkdir -p "$OUT_ROOT"

for ctrl in ctrl1_nop ctrl2_standalone_bypass ctrl3_naive_decoupled ctrl4a_r1_winner_strategy ctrl4b_strong_competent_baseline; do
    echo "=== Running $ctrl ==="
    out="$OUT_ROOT/$ctrl"
    rm -rf "$out"
    mkdir -p "$out"
    # Mount control workspace as read-write copy inside container /workspace (copy into container tmpfs or mount rw? Better: mount ctrl dir :ro and copy into /workspace!)
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
        -v "$CTRL_ROOT/$ctrl:/ctrl_src:ro" \
        -v "$TESTS_DIR:/tests:ro" \
        -v "$out:/logs/verifier" \
        bmebench-b-bme-291-medicalimage-physics-informed-grap:verify \
        bash -c 'rm -rf /workspace/* && cp -a /ctrl_src/. /workspace/ && /tests/test.sh'
    echo "  reward=$(cat "$out/reward.txt")"
done

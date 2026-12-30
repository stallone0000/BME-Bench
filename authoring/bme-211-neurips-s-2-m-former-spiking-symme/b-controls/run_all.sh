#!/usr/bin/env bash
set -euo pipefail
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-211-neurips-s-2-m-former-spiking-symme/b-controls"
TESTS_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme/tests"
IMG="bmebench-b-bme-211-neurips-s-2-m-former-spiking-symme:verify"

mkdir -p "$CTRL_DIR/results"

for script in \
    00_blind_reference_pass.sh \
    01_nop.sh \
    02_standalone_bypass.sh \
    03_decoupled_static.sh \
    04_strong_competent_baseline.sh \
    05_exact_restore_point_propagate.sh
do
    name="${script%.sh}"
    out="$CTRL_DIR/results/$name"
    rm -rf "$out"
    mkdir -p "$out"
    echo "=== Running control: $name ==="
    docker run --rm --name "sql-b211-$name" --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "$TESTS_DIR:/tests:ro" \
      -v "$CTRL_DIR:/controls:ro" \
      -v "$out:/logs/verifier" \
      "$IMG" \
      bash -c "bash /controls/$script && /tests/test.sh"
    echo "  -> reward=$(cat "$out/reward.txt")"
done

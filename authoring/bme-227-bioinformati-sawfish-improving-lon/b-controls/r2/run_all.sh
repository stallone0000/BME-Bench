#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-227-bioinformati-sawfish-improving-lon"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-227-bioinformati-sawfish-improving-lon/b-controls/r2"
IMG="bmebench-b-bme-227-bioinformati-sawfish-improving-lon:verify"

for ctrl in nop standalone_bypass decoupled_static strong_competent_baseline r1_winner_germline_exact; do
  echo "=========================================="
  echo "Running control: $ctrl"
  echo "=========================================="
  OUT_DIR="$CTRL_DIR/out_$ctrl"
  rm -rf "$OUT_DIR"
  mkdir -p "$OUT_DIR"
  if [ "$ctrl" = "nop" ]; then
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "$TASK_DIR/tests:/tests:ro" \
      -v "$OUT_DIR:/logs/verifier" \
      "$IMG" bash /tests/test.sh
  else
    docker run --rm --cpus=2 \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -v "$TASK_DIR/tests:/tests:ro" \
      -v "$CTRL_DIR/$ctrl.cpp:/tmp/ext.cpp:ro" \
      -v "$OUT_DIR:/logs/verifier" \
      "$IMG" bash -euo pipefail -c '
        awk "/\/\/ BEGIN EXTENSION/{print; exit} {print}" /workspace/src/graph.cpp > /tmp/prefix.cpp
        cat /tmp/prefix.cpp /tmp/ext.cpp > /workspace/src/graph.cpp
        bash /tests/test.sh
      '
  fi
  echo "Reward($ctrl) = $(cat "$OUT_DIR/reward.txt")"
done

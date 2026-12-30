#!/usr/bin/env bash
set -euo pipefail

BASE="/data/shared/benchmarks/bme-bench/authoring/bme-233-bioinformati-faster-inference-of-c/b-controls"
TESTS="/data/shared/benchmarks/bme-bench/tasks/bme-233-bioinformati-faster-inference-of-c/tests"
IMG="bmebench-b-bme-233-bioinformati-faster-inference-of-c:verify"

for ctrl in ctrl1_nop ctrl2_standalone_bypass ctrl3_decoupled_naive ctrl4_strong_competent ctrl5_r0_winner; do
  echo "========================================"
  echo "Running control: ${ctrl}"
  outdir="${BASE}/out_${ctrl}"
  rm -rf "${outdir}" && mkdir -p "${outdir}"
  docker run --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "${TESTS}:/tests:ro" \
    -v "${BASE}/${ctrl}/migration.py:/workspace/sfs/migration.py:ro" \
    -v "${BASE}/${ctrl}/lift.py:/workspace/sfs/lift.py:ro" \
    -v "${outdir}:/logs/verifier" \
    "${IMG}" /tests/test.sh
  echo "Reward (${ctrl}): $(cat "${outdir}/reward.txt")"
done

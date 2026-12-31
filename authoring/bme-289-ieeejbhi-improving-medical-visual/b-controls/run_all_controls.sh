#!/usr/bin/env bash
set -euo pipefail

BASE="/data/shared/benchmarks/bme-bench"
TASK="${BASE}/tasks/bme-289-ieeejbhi-improving-medical-visual"
AUTH="${BASE}/authoring/bme-289-ieeejbhi-improving-medical-visual"
CTRL="${AUTH}/b-controls"
IMG="bmebench-b-bme-289-ieeejbhi-improving-medical-visual:verify"

chmod +x "${CTRL}"/c*.sh

for script in c1_nop.sh c2_standalone_bypass.sh c3_decoupled_static.sh c4_strong_competent_baseline.sh c5_r0_winner_replay.sh c6_role_a_strong_baseline.sh; do
    name="${script%.sh}"
    out_dir="${CTRL}/results/${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 --memory=4g \
      -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      -e CUDA_VISIBLE_DEVICES="" \
      -v "${TASK}/tests:/tests:ro" \
      -v "${CTRL}:/controls:ro" \
      -v "${AUTH}/a-controls/r0_winner:/r0_winner:ro" \
      -v "${AUTH}/a-controls/strong_competent_baseline:/a_strong:ro" \
      -v "${out_dir}:/logs/verifier" \
      "${IMG}" bash -c "bash /controls/${script} && bash /tests/test.sh"
    echo "Reward (${name}): $(cat "${out_dir}/reward.txt")"
done

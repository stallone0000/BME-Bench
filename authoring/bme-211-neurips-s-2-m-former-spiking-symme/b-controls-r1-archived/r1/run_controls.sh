#!/usr/bin/env bash
set -u
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-211-neurips-s-2-m-former-spiking-symme"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-211-neurips-s-2-m-former-spiking-symme/b-controls/r1"
OUT_DIR="${CTRL_DIR}/results"
IMG="bmebench-b-bme-211-neurips-s-2-m-former-spiking-symme:verify"
mkdir -p "$OUT_DIR"

for script in "$@"; do
    name=$(basename "$script" .sh)
    echo "=== Running control: ${name} ==="
    res_dir="${OUT_DIR}/${name}"
    rm -rf "$res_dir"
    mkdir -p "$res_dir"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${TASK_DIR}/solution:/solution_ref:ro" \
        -v "${script}:/control.sh:ro" \
        -v "${res_dir}:/logs/verifier" \
        "$IMG" \
        bash -c "bash /control.sh && bash /tests/test.sh" \
        > "${res_dir}/stdout.log" 2>&1
    rc=$?
    rew=$(cat "${res_dir}/reward.txt" 2>/dev/null || echo "MISSING")
    echo "Control ${name}: rc=${rc} reward=${rew}"
done

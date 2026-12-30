#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-168-miccai-tfusoperator-operator-learn"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-168-miccai-tfusoperator-operator-learn"
CTRL_DIR="${AUTH_DIR}/b-controls/r2"
IMAGE="bmebench-b-bme-168-miccai-tfusoperator-operator-learn:verify"

run_one() {
    local name="$1"
    local setup_cmd="$2"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo ">>> Running control: ${name} ..."
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/src_tests:ro" \
        -v "${CTRL_DIR}:/ctrl:ro" \
        -v "${AUTH_DIR}/a-controls/r1_winner:/r1_winner:ro" \
        -v "${out_dir}:/logs/verifier" \
        "${IMAGE}" bash -lc "
            set -e
            cp -r /src_tests /tests
            chmod +x /tests/test.sh /tests/verify.py
            ${setup_cmd}
            /tests/test.sh
        "
    echo "<<< ${name}: reward=$(cat "${out_dir}/reward.txt")"
}

run_one "c2_standalone_bypass"   "python3 /ctrl/install_control.py standalone_bypass"
run_one "c3_decoupled_static"    "python3 /ctrl/install_control.py decoupled_static"
run_one "c4_strong_no_optical"   "python3 /ctrl/install_control.py strong_no_optical"
run_one "c5_strong_no_hydro"     "python3 /ctrl/install_control.py strong_no_hydro"
run_one "c6_strong_ekf_no_shocks" "python3 /ctrl/install_control.py strong_ekf_no_shocks"
run_one "c7_archived_r1_winner"  "bash /r1_winner/solve.sh && chmod 644 /workspace/models/*.py"
run_one "c8_strong_local_unwrap" "python3 /ctrl/install_control.py strong_local_unwrap"
run_one "independent_b_ref_full" "python3 /ctrl/install_control.py full"

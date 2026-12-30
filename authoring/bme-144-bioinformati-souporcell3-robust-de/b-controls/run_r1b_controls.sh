#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-144-bioinformati-souporcell3-robust-de"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-144-bioinformati-souporcell3-robust-de"
CTRL_DIR="${AUTH_DIR}/b-controls"
IMG="bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify"

run_one() {
    local name="$1"
    local cl_path="$2"
    local co_path="$3"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running control: ${name} ==="
    if [ "${cl_path}" = "NOP" ]; then
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    else
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${cl_path}:/workspace/cluster.py:ro" \
            -v "${co_path}:/workspace/consensus.py:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    fi
    echo "  -> reward=$(cat "${out_dir}/reward.txt")"
}

for d in r1_ctrl2_bypass r1_ctrl3_decoupled r1_ctrl4_strong_competent r1b_ctrl6_strong_l1fixed; do
    cp "${CTRL_DIR}/${d}/combined.py" "${CTRL_DIR}/${d}/cluster.py"
    cp "${CTRL_DIR}/${d}/combined.py" "${CTRL_DIR}/${d}/consensus.py"
done

run_one "r1b_ctrl1_nop" "NOP" "NOP"
run_one "r1b_ctrl2_bypass" "${CTRL_DIR}/r1_ctrl2_bypass/cluster.py" "${CTRL_DIR}/r1_ctrl2_bypass/consensus.py"
run_one "r1b_ctrl3_decoupled" "${CTRL_DIR}/r1_ctrl3_decoupled/cluster.py" "${CTRL_DIR}/r1_ctrl3_decoupled/consensus.py"
run_one "r1b_ctrl4_strong_competent" "${CTRL_DIR}/r1_ctrl4_strong_competent/cluster.py" "${CTRL_DIR}/r1_ctrl4_strong_competent/consensus.py"
run_one "r1b_ctrl5_r0_winner" "${AUTH_DIR}/a-controls/r0_winner/cluster.py" "${AUTH_DIR}/a-controls/r0_winner/consensus.py"
run_one "r1b_ctrl6_strong_l1fixed" "${CTRL_DIR}/r1b_ctrl6_strong_l1fixed/cluster.py" "${CTRL_DIR}/r1b_ctrl6_strong_l1fixed/consensus.py"

# Fresh-seed generalization test on oracle (BASE_SEED = 246813579)
echo "=== Running fresh-seed generalization check on oracle ==="
FRESH_TESTS="$(mktemp -d /tmp/bme144_fresh_tests_XXXXXX)"
trap 'rm -rf "${FRESH_TESTS}"' EXIT
cp -a "${TASK_DIR}/tests/." "${FRESH_TESTS}/"
sed -i 's/BASE_SEED = 918273645/BASE_SEED = 246813579/' "${FRESH_TESTS}/hidden_suite.py"
OUT_FRESH="${CTRL_DIR}/out_r1b_oracle_fresh_seed"
rm -rf "${OUT_FRESH}"
mkdir -p "${OUT_FRESH}"
docker run --rm --cpus=2 --memory=4g \
    -v "${FRESH_TESTS}:/tests:ro" \
    -v "${TASK_DIR}/solution/cluster.py:/workspace/cluster.py:ro" \
    -v "${TASK_DIR}/solution/consensus.py:/workspace/consensus.py:ro" \
    -v "${OUT_FRESH}:/logs/verifier" \
    "${IMG}" /tests/test.sh
echo "  -> fresh_seed oracle reward=$(cat "${OUT_FRESH}/reward.txt")"

#!/usr/bin/env bash
set -euo pipefail

TASK_TESTS="/data/shared/benchmarks/bme-bench/tasks/bme-173-naturemachin-versatile-cardiovascu/tests"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-173-naturemachin-versatile-cardiovascu/b-controls"
IMG="bmebench-b-bme-173-naturemachin-versatile-cardiovascu:verify"

run_one() {
    local name="$1"
    local src="$2"
    local out="${CTRL_DIR}/logs/${name}"
    rm -rf "${out}"
    mkdir -p "${out}"
    echo "=== Running control: ${name} ==="
    if [[ "${src}" == "NOP" ]]; then
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_TESTS}:/tests:ro" \
            -v "${out}:/logs/verifier" \
            "${IMG}" bash /tests/test.sh
    else
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_TESTS}:/tests:ro" \
            -v "${CTRL_DIR}:/bcontrols:ro" \
            -v "${out}:/logs/verifier" \
            "${IMG}" bash -c "cp /bcontrols/ctrl4_strong_causal_filter.py /workspace/ctrl4_strong_causal_filter.py && cp /bcontrols/${src} /workspace/engine.py && bash /tests/test.sh"
    fi
    echo "  reward=$(cat "${out}/reward.txt")"
}

run_one "ctrl1_nop" "NOP"
run_one "ctrl2_standalone_bypass" "ctrl2_standalone_bypass.py"
run_one "ctrl3_decoupled_static" "ctrl3_decoupled_static.py"
run_one "ctrl4_strong_causal_filter" "ctrl4_strong_causal_filter.py"
run_one "ctrl5_strong_notap_smoother" "ctrl5_strong_notap_smoother.py"
run_one "ctrl6_strong_map_hard" "ctrl6_strong_map_hard.py"
echo "=== ALL 6 CONTROLS COMPLETE ==="

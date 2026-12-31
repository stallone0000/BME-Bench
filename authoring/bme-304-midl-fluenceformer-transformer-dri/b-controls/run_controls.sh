#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-304-midl-fluenceformer-transformer-dri"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-304-midl-fluenceformer-transformer-dri/b-controls"
IMG="bmebench-b-bme-304-midl-fluenceformer-transformer-dri:verify"

mkdir -p "${CTRL_DIR}/logs"

run_one() {
    local name="$1"
    local script="$2"
    local extra="$3"
    local logdir="${CTRL_DIR}/logs/${name}"
    rm -rf "${logdir}" && mkdir -p "${logdir}"
    echo "=== Running control: ${name} ==="
    if [ -n "${script}" ]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${CTRL_DIR}/${script}:/tmp/cand.py:ro" \
            -v "${logdir}:/logs/verifier" \
            "${IMG}" bash -c "cp /tmp/cand.py /workspace/predict_save.py ${extra} && /tests/test.sh"
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${logdir}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    fi
    echo "  reward=$(cat "${logdir}/reward.txt")"
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print("  counts:", d.get("counts"), "elapsed:", d.get("elapsed_sec"), "rss_mb:", d.get("worker_peak_rss_mb"))
if d.get("pooled"):
    print("  pooled:", d["pooled"])
    print("  regmax:", d["regime_max"])
    print("  safety_max:", d.get("safety_max"))
if d.get("error"):
    print("  error:", d["error"])
' "${logdir}/results.json"
}

run_one "ctrl1_nop" "" ""
run_one "ctrl2_standalone_bypass" "ctrl2_standalone_bypass.py" "&& echo '# tampered' >> /workspace/predict.py"
run_one "ctrl3_decoupled_pure_dose" "ctrl3_decoupled_pure_dose.py" ""
run_one "ctrl4_strong_competent" "ctrl4_strong_competent.py" ""

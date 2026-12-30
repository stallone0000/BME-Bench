#!/usr/bin/env bash
set -uo pipefail

IMG="bmebench-b-bme-209-miccai-precise-as-personalized-rei:verify"
TESTS_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-209-miccai-precise-as-personalized-rei/tests"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-209-miccai-precise-as-personalized-rei/b-controls"
LOGS_DIR="${CTRL_DIR}/logs"
mkdir -p "${LOGS_DIR}"

run_ctrl() {
    local name="$1"
    local study_src="$2"
    local exam_src="$3"
    local mode="$4"
    local out_dir="${LOGS_DIR}/${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"

    local mounts=(-v "${TESTS_DIR}:/tests:ro" -v "${out_dir}:/logs/verifier")
    if [[ -n "${study_src}" ]]; then
        mounts+=(-v "${study_src}:/workspace/afa/study.py:ro")
    fi
    if [[ -n "${exam_src}" ]]; then
        mounts+=(-v "${exam_src}:/workspace/afa/exam.py:ro")
    fi

    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -e CONTROL_MODE="${mode}" \
        "${mounts[@]}" \
        "${IMG}" bash /tests/test.sh > "${out_dir}/stdout.log" 2>&1

    python3 - "${name}" "${out_dir}/results.json" "${out_dir}/reward.txt" <<'PY'
import json, sys
name, res_p, rew_p = sys.argv[1], sys.argv[2], sys.argv[3]
rew = open(rew_p).read().strip()
d = json.load(open(res_p))
c = d["counts"]
fams_failed = [k for k, v in d["families"].items() if v["fail"] > 0]
means = d.get("summary", {}).get("col_means", {})
m_str = " ".join(f"{k.split('_')[0]}={v:.3f}" for k, v in means.items() if v is not None)
print(f"{name:24s} | reward={rew} | pass={c['pass']:2d}/{c['total']:2d} fail={c['fail']:2d} | failed_fams={len(fams_failed)} {fams_failed} | {m_str}")
PY
}

echo "=== Running 7 Independent Wrong Controls Against Frozen /tests/test.sh ==="
run_ctrl "c1_nop" "" "" "nop"
run_ctrl "c2_standalone_bypass" "${CTRL_DIR}/bypass_study.py" "${CTRL_DIR}/control_exam.py" "standalone_bypass"
run_ctrl "c3_decoupled_static" "${CTRL_DIR}/exact_study.py" "${CTRL_DIR}/control_exam.py" "decoupled_static"
run_ctrl "c4_strong_tuned_det_dp" "${CTRL_DIR}/exact_study.py" "${CTRL_DIR}/control_exam.py" "strong_tuned_det_dp"
run_ctrl "c5_strong_uniform_avg_lp" "${CTRL_DIR}/exact_study.py" "${CTRL_DIR}/control_exam.py" "strong_uniform_avg_lp"
run_ctrl "c6_strong_endpoint_z_lp" "${CTRL_DIR}/exact_study.py" "${CTRL_DIR}/control_exam.py" "strong_endpoint_z_lp"
run_ctrl "c7_r0_strategy_replay" "${CTRL_DIR}/exact_study.py" "${CTRL_DIR}/control_exam.py" "r0_strategy_replay"

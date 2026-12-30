#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-209-miccai-precise-as-personalized-rei"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-209-miccai-precise-as-personalized-rei/b-controls"
LOG_ROOT="${CTRL_DIR}/logs"
IMAGE="bmebench-b-bme-209-miccai-precise-as-personalized-rei:verify"

rm -rf "${LOG_ROOT}"
mkdir -p "${LOG_ROOT}"

run_one() {
    local name="$1"
    local study_src="$2"
    local exam_src="$3"
    local mode="$4"
    local out_dir="${LOG_ROOT}/${name}"
    mkdir -p "${out_dir}"

    local cmd="/tests/test.sh"
    local mounts=(
        -v "${TASK_DIR}/tests:/tests:ro"
        -v "${out_dir}:/logs/verifier"
    )
    if [ "${study_src}" != "NONE" ]; then
        mounts+=(-v "${study_src}:/workspace/afa/study.py:ro")
    fi
    if [ "${exam_src}" != "NONE" ]; then
        mounts+=(-v "${exam_src}:/workspace/afa/exam.py:ro")
    fi

    echo "=== Running control: ${name} (mode=${mode}) ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -e "BME_CONTROL_MODE=${mode}" \
        "${mounts[@]}" \
        "${IMAGE}" \
        bash -c "${cmd}"
    echo "  reward.txt = $(cat "${out_dir}/reward.txt")"
}

run_one "1_nop" "NONE" "NONE" "none"
run_one "2_standalone_bypass" "${CTRL_DIR}/standalone_bypass/study.py" "${CTRL_DIR}/control_exam.py" "minimax"
run_one "3_decoupled_static" "${CTRL_DIR}/clean_study.py" "${CTRL_DIR}/control_exam.py" "decoupled_static"
run_one "4_strong_det_subg" "${CTRL_DIR}/clean_study.py" "${CTRL_DIR}/control_exam.py" "strong_det_subg"
run_one "5_strong_avg_pop" "${CTRL_DIR}/clean_study.py" "${CTRL_DIR}/control_exam.py" "strong_avg_pop"
run_one "6_strong_rh_2step" "${CTRL_DIR}/clean_study.py" "${CTRL_DIR}/control_exam.py" "strong_rh_2step"
run_one "0_blind_ref_lp" "${CTRL_DIR}/clean_study.py" "${CTRL_DIR}/control_exam.py" "minimax"

python3 - <<'EOF'
import json, pathlib
log_root = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-209-miccai-precise-as-personalized-rei/b-controls/logs")
for d in sorted(log_root.iterdir()):
    res = json.loads((d / "results.json").read_text())
    rew = (d / "reward.txt").read_text().strip()
    fams_fail = [k for k, v in res["families"].items() if not v["passed"]]
    print(f"{d.name:24s} | reward={rew} | pass={res['counts']['pass']}/{res['counts']['total']} | "
          f"col_means={res.get('summary', {}).get('col_means')} | sec={res.get('summary', {}).get('total_verify_sec')} | "
          f"rss={res.get('summary', {}).get('peak_rss_mib')}MiB | failed_fams={len(fams_fail)} {fams_fail}")
EOF

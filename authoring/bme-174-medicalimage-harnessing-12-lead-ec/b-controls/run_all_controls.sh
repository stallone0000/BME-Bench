#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-174-medicalimage-harnessing-12-lead-ec"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-174-medicalimage-harnessing-12-lead-ec/b-controls"
IMG="bmebench-b-bme-174-medicalimage-harnessing-12-lead-ec:verify"

python3 "${CTRL_DIR}/make_controls.py"

for ctrl in c1_nop c2_standalone_bypass c3_decoupled_naive c4_strong_competent_dense c5_strong_competent_2step_sparse; do
    echo "================ Running control: ${ctrl} ================"
    LOG_OUT="${CTRL_DIR}/${ctrl}/logs"
    rm -rf "${LOG_OUT}"
    mkdir -p "${LOG_OUT}"
    if [[ "${ctrl}" == "c1_nop" ]]; then
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${LOG_OUT}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    else
        docker run --rm --cpus=2 --memory=4g \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${CTRL_DIR}/${ctrl}/electrophysiology_functions.py:/workspace/electrophysiology_functions.py:ro" \
            -v "${CTRL_DIR}/${ctrl}/ecg_functions.py:/workspace/ecg_functions.py:ro" \
            -v "${LOG_OUT}:/logs/verifier" \
            "${IMG}" /tests/test.sh
    fi
    echo "Control ${ctrl} reward: $(cat "${LOG_OUT}/reward.txt")"
done

python3 - <<'PY'
import json, pathlib
ctrl_dir = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-174-medicalimage-harnessing-12-lead-ec/b-controls")
print("\n=== WRONG-CONTROL SUMMARY MATRIX ===")
for ctrl in ["c1_nop", "c2_standalone_bypass", "c3_decoupled_naive", "c4_strong_competent_dense", "c5_strong_competent_2step_sparse"]:
    res = json.loads((ctrl_dir / ctrl / "logs" / "results.json").read_text())
    rew = (ctrl_dir / ctrl / "logs" / "reward.txt").read_text().strip()
    c = res["counts"]
    p = res.get("pooled", {})
    w = res.get("worst_regime", {})
    def fmt(d):
        if not d: return "N/A"
        return " ".join(f"{k[:4]}={v.get('value'):.3f}" if v.get("value") is not None else f"{k[:4]}=None" for k, v in d.items())
    print(f"{ctrl:32s} | reward={rew} | pass={c['pass']:3d}/{c['total']:3d} fail={c['fail']:3d} | sec={res.get('elapsed_sec',0):5.1f} | pooled: {fmt(p)}")
PY

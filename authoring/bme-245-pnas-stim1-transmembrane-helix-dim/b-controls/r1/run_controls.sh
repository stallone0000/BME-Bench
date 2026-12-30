#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-245-pnas-stim1-transmembrane-helix-dim"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-245-pnas-stim1-transmembrane-helix-dim"
R1_DIR="${AUTH_DIR}/b-controls/r1"
IMG="bmebench-b-bme-245-pnas-stim1-transmembrane-helix-dim:verify"

run_one() {
    local name="$1"
    local rc_ext="$2"
    local sel_ext="$3"
    local out_dir="${R1_DIR}/out/${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}/ws" "${out_dir}/logs"

    cp -r "${TASK_DIR}/environment/core" "${out_dir}/ws/core"
    cp "${TASK_DIR}/environment/driver.py" "${out_dir}/ws/driver.py"

    python3 - "${TASK_DIR}/environment" "${out_dir}/ws" "${rc_ext}" "${sel_ext}" <<'PY'
import pathlib, sys
env, ws, rc_ext, sel_ext = map(pathlib.Path, sys.argv[1:5])
marker = "# === EXTENSION ===\n"
for fname, ext in [("rcmodel.py", rc_ext), ("selector.py", sel_ext)]:
    if str(ext) != "KEEP":
        prefix = (env / "core" / fname).read_text().split(marker)[0] + marker
        (ws / "core" / fname).write_text(prefix + ext.read_text())
PY

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 --network=none \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "${out_dir}/ws:/workspace:ro" \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${out_dir}/logs:/logs/verifier" \
        "${IMG}" bash /tests/test.sh

    echo "Reward(${name}): $(cat "${out_dir}/logs/reward.txt")"
    python3 - "${out_dir}/logs/results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("  counts:", d["counts"], "meta:", d.get("meta", {}))
failed = [c for c in d["cases"] if not c["passed"]]
for c in failed[:12]:
    print(f"    FAIL {c['family']} :: {c['name']} -> {c.get('detail','')}")
if len(failed) > 12:
    print(f"    ... and {len(failed)-12} more failures")
PY
}

run_one "02_standalone_bypass" "${R1_DIR}/02_standalone_bypass/rcmodel.py" "KEEP"
run_one "03_decoupled_static" "${R1_DIR}/03_decoupled_static/rcmodel.py" "${R1_DIR}/03_decoupled_static/selector.py"
run_one "04_strong_competent_baseline" "${R1_DIR}/04_strong_competent_baseline/rcmodel.py" "${R1_DIR}/04_strong_competent_baseline/selector.py"
# run_one "05_r0_winner" "${AUTH_DIR}/a-controls/r0_winner/rcmodel.py" "${AUTH_DIR}/a-controls/r0_winner/selector.py"

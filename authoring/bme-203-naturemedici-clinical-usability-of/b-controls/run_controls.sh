#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-203-naturemedici-clinical-usability-of"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-203-naturemedici-clinical-usability-of/b-controls"
IMG="bmebench-b-bme-203-naturemedici-clinical-usability-of:verify"
OUT_DIR="${CTRL_DIR}/results"

mkdir -p "${OUT_DIR}"
cleanup() {
    docker rmi -f "${IMG}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Building verification image ${IMG}..."
docker build -t "${IMG}" "${TASK_DIR}/environment"

run_one_control() {
    local name="$1"
    local frag="$2"
    local work_tmp
    work_tmp="$(mktemp -d /tmp/bme203_ctrl_XXXXXX)"
    local log_tmp="${OUT_DIR}/${name}"
    rm -rf "${log_tmp}"
    mkdir -p "${log_tmp}"

    cp -a "${TASK_DIR}/environment/." "${work_tmp}/"
    if [ -n "${frag}" ]; then
        python3 -c '
import sys
att_path, frag_path = sys.argv[1], sys.argv[2]
raw = open(att_path, "rb").read()
marker = b"    # PANEL EXTENSION\n"
idx = raw.index(marker)
prefix = raw[:idx + len(marker)]
frag_txt = open(frag_path, "rb").read()
# Strip leading docstring line if present
lines = frag_txt.splitlines(keepends=True)
start = 0
for i, ln in enumerate(lines):
    if ln.startswith(b"    def "):
        start = i
        break
open(att_path, "wb").write(prefix + b"".join(lines[start:]))
' "${work_tmp}/att_mil.py" "${frag}"
    fi

    echo "=== Running control: ${name} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "${work_tmp}:/workspace" \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${log_tmp}:/logs/verifier" \
        "${IMG}" \
        bash /tests/test.sh

    rm -rf "${work_tmp}"
}

run_one_control "ctrl1_nop" ""
run_one_control "ctrl2_standalone_bypass" "${CTRL_DIR}/ctrl2_standalone_bypass.py.frag"
run_one_control "ctrl3_decoupled_naive" "${CTRL_DIR}/ctrl3_decoupled_naive.py.frag"
run_one_control "ctrl4_strong_competent" "${CTRL_DIR}/ctrl4_strong_competent.py.frag"
run_one_control "ctrl5_audit_boundary_bug" "${CTRL_DIR}/ctrl5_audit_boundary_bug.py.frag"

python3 -c '
import json, pathlib
out_dir = pathlib.Path("'"${OUT_DIR}"'")
for name in ["ctrl1_nop", "ctrl2_standalone_bypass", "ctrl3_decoupled_naive", "ctrl4_strong_competent", "ctrl5_audit_boundary_bug"]:
    r = (out_dir / name / "reward.txt").read_text().strip()
    d = json.loads((out_dir / name / "results.json").read_text())
    m = d.get("metrics", {})
    fams_fail = [k for k, v in d["families"].items() if v["fail"] > 0]
    cnt = d["counts"]
    print(f"\n[{name}] reward={r} counts={cnt} failed_families={fams_fail}")
    if "pooled_scores" in m:
        print("  pooled:", {k: round(v, 5) for k, v in m["pooled_scores"].items()})
        print("  max_safety:", {k: round(v, 5) for k, v in m["max_safety_scores"].items()})
    print("  max_audit_abs_err:", m.get("max_audit_abs_err"), "elapsed:", m.get("total_verify_sec"))
'

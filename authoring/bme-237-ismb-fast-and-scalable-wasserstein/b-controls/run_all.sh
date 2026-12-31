#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-237-ismb-fast-and-scalable-wasserstein"
AUTH_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-237-ismb-fast-and-scalable-wasserstein"
CTRL_DIR="${AUTH_DIR}/b-controls"
IMAGE="bmebench-b-bme-237-ismb-fast-and-scalable-wasserstein:verify"

run_one() {
    local name="$1"
    local ot_file="$2"
    local out_dir="${CTRL_DIR}/out_${name}"
    rm -rf "${out_dir}"
    mkdir -p "${out_dir}"
    echo "=== Running ${name} ==="
    if [[ -n "${ot_file}" ]]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${ot_file}:/workspace/panel/ot.py:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMAGE}" /tests/test.sh
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
            -v "${TASK_DIR}/tests:/tests:ro" \
            -v "${out_dir}:/logs/verifier" \
            "${IMAGE}" /tests/test.sh
    fi
    python3 - "${out_dir}/results.json" "${name}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
name = sys.argv[2]
print(f"[{name}] reward={d['reward']} counts={d['counts']} wall={d['summary'].get('total_verify_sec')}s rss={d['summary'].get('peak_rss_mib')}MiB")
fams = {k: f"{v['pass']}/{v['total']}" for k, v in d["families"].items()}
print(f"  families: {fams}")
if name in ("oracle", "strong_competent_baseline", "r1_winner"):
    hrs = []
    for c in d["cases"]:
        if c["family"].startswith("regime_") or c["family"] == "pooled_multi_regime_sla":
            m = c.get("metrics")
            if m and "headroom_pct" in m:
                hrs.append((m["headroom_pct"], c["name"]))
                if name == "oracle" or not c["passed"]:
                    print(f"  {c['name']:26s}: {m['value']:.6f} <= {m['ceiling']:.6f} ({m['headroom_pct']:+6.2f}%) pass={c['passed']}")
    if hrs:
        print(f"  HEADROOM RANGE: min={min(hrs)}, max={max(hrs)}")
PY
}

run_one "oracle" "${TASK_DIR}/solution/fit.py"
run_one "nop" ""
run_one "standalone_bypass" "${CTRL_DIR}/ctrl_standalone_bypass.py"
run_one "decoupled_static_naive" "${CTRL_DIR}/ctrl_decoupled_static_naive.py"
run_one "strong_competent_baseline" "${CTRL_DIR}/ctrl_strong_competent.py"
run_one "r1_winner" "${AUTH_DIR}/a-controls/r1_winner/panel/ot.py"

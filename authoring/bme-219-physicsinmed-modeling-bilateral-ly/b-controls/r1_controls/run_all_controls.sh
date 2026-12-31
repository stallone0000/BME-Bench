#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-219-physicsinmed-modeling-bilateral-ly"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-219-physicsinmed-modeling-bilateral-ly/b-controls/r1_controls"
OUT_DIR="${CTRL_DIR}/logs"
mkdir -p "$OUT_DIR"

for VARIANT in oracle nop standalone_bypass decoupled_no_res no_H_sep alt_huber convex_dvh; do
    VLOG="${OUT_DIR}/${VARIANT}"
    rm -rf "$VLOG"
    mkdir -p "$VLOG"
    echo ">>> Running variant: ${VARIANT}"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}:/ctrl:ro" \
        -v "${VLOG}:/logs/verifier" \
        bmebench-b-bme-219-physicsinmed-modeling-bilateral-ly:verify \
        bash -c "python3 /ctrl/make_variant.py ${VARIANT} && /tests/test.sh"
    python3 - "$VARIANT" "$VLOG" <<'PY'
import json, pathlib, sys
variant, vlog = sys.argv[1], pathlib.Path(sys.argv[2])
d = json.loads((vlog / "results.json").read_text())
rw = (vlog / "reward.txt").read_text().strip()
s = d.get("summary", {})
pm = s.get("pooled_means", {})
rm = s.get("regime_means", {})
print(f"  [{variant}] reward={rw} counts={d['counts']} elapsed={s.get('elapsed_sec')}s rss={s.get('peak_rss_mib')}MiB cpu_ratio={s.get('cpu_ratio')}")
if pm:
    print(f"    pooled: {pm}")
if rm and variant == "oracle":
    lims_p = s["pooled_limits"]
    lims_r = s["regime_limits"]
    print("    pooled headroom (%):", {k: round((lims_p[k]-pm[k])/lims_p[k]*100, 1) for k in lims_p if pm.get(k) is not None})
    for rn, vals in rm.items():
        hr = {k: round((lims_r[k]-vals[k])/lims_r[k]*100, 1) for k in lims_r if vals.get(k) is not None}
        print(f"    regime {rn}: {vals} | HR%={hr}")
failed_fams = {k: v for k, v in d["families"].items() if v["fail"] > 0}
if failed_fams:
    print(f"    failed_families: {failed_fams}")
PY
done

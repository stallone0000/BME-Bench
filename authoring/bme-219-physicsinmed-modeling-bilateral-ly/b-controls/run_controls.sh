#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-219-physicsinmed-modeling-bilateral-ly"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-219-physicsinmed-modeling-bilateral-ly/b-controls"
IMG="bmebench-b-bme-219-physicsinmed-modeling-bilateral-ly:verify"

mkdir -p "${CTRL_DIR}/out"

for mode in nop standalone_bypass decoupled_naive strong_competent min_mask_only independent_oracle; do
    OUT="${CTRL_DIR}/out/${mode}"
    rm -rf "${OUT}"
    mkdir -p "${OUT}"
    echo "=== Running control: ${mode} ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "${TASK_DIR}/tests:/tests:ro" \
        -v "${CTRL_DIR}/apply_control.py:/tmp/apply_control.py:ro" \
        -v "${OUT}:/logs/verifier" \
        "${IMG}" \
        bash -c "python3 /tmp/apply_control.py ${mode} && /tests/test.sh"
    python3 - "${mode}" "${OUT}" <<'PY'
import json, pathlib, sys
mode, out = sys.argv[1], pathlib.Path(sys.argv[2])
rew = (out / "reward.txt").read_text().strip()
res = json.loads((out / "results.json").read_text())
c = res["counts"]
fams = res["families"]
failed_fams = [k for k, v in fams.items() if v.get("fail", 0) > 0]
pool = fams.get("pooled_sla_and_resources", {})
print(f"  reward={rew} | total={c['total']} pass={c['pass']} fail={c['fail']} | failed_families={len(failed_fams)}")
if "pooled" in pool:
    print(f"  pooled={pool['pooled']}")
    print(f"  headroom_pct={pool['pooled_headroom_pct']}")
if "metrics" in pool:
    print(f"  metrics={pool['metrics']}")
if failed_fams:
    print(f"  failed_family_names={failed_fams[:6]}" + ("..." if len(failed_fams) > 6 else ""))
PY
done

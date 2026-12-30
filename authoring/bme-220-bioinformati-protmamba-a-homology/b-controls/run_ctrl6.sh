#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-220-bioinformati-protmamba-a-homology"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls"
LOG_DIR="${CTRL_DIR}/out/ctrl6_strong_adjoint"
IMG="bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

rm -rf "${LOG_DIR}"
mkdir -p "${LOG_DIR}"

docker run --rm --cpus=2 \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  -v "${TASK_DIR}/tests:/tests:ro" \
  -v "${CTRL_DIR}:/controls:ro" \
  -v "${LOG_DIR}:/logs/verifier" \
  "${IMG}" bash -lc "
    python3 - <<'PY'
import pathlib
fim = pathlib.Path('/workspace/core/fim.py')
mod = pathlib.Path('/workspace/core/modules.py')
fim.write_text(fim.read_text().replace('    raise NotImplementedError', '''    import sys
    if '/controls' not in sys.path:
        sys.path.insert(0, '/controls')
    from controls import clean_pack_impl
    return clean_pack_impl(rows, spans)'''))
mod.write_text(mod.read_text().replace('    raise NotImplementedError', '''    import sys
    if '/controls' not in sys.path:
        sys.path.insert(0, '/controls')
    from ctrl6_strong_adjoint import compress_strong_adjoint
    return compress_strong_adjoint(ids, positions, key)'''))
PY
    /tests/test.sh
  "

echo "Reward: $(cat "${LOG_DIR}/reward.txt")"
python3 - <<'PY'
import json, pathlib
p = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls/out/ctrl6_strong_adjoint/results.json")
r = json.loads(p.read_text())
print("counts:", r["counts"], "elapsed:", r["summary"]["elapsed_sec"])
print("families:", {k: f"{v['pass']}/{v['total']}" for k, v in r["families"].items()})
s = r["summary"]
if s.get("suite_means"):
    for m in ("switch", "preview", "full", "shared", "moved", "handoff"):
        sm = s["suite_means"][m]; sc = s["suite_ceilings"][m]
        mf = s["max_family_metrics"][m]; fc = s["each_family_ceilings"][m]
        print(f"  {m:8s}: mean={sm:.6g}/{sc:.6g} ({(sc-sm)/sc*100:+6.2f}%)  max={mf:.6g}/{fc:.6g} ({(fc-mf)/fc*100:+6.2f}%)")
else:
    for c in [c for c in r["cases"] if not c["passed"]][:12]:
        print("  FAIL", c["family"], c["id"], ":", c["detail"][:120])
PY

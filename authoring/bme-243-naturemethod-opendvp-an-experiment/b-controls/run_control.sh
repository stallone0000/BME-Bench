#!/usr/bin/env bash
set -euo pipefail

CTRL_NAME="$1"
APPLY_SCRIPT="${2:-}"
TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-243-naturemethod-opendvp-an-experiment"
OUT_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-243-naturemethod-opendvp-an-experiment/b-controls/out_${CTRL_NAME}"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

DOCKER_ARGS=(
  run --rm --cpus=2
  -e OPENBLAS_NUM_THREADS=2
  -e OMP_NUM_THREADS=2
  -e MKL_NUM_THREADS=2
  -e TORCH_NUM_THREADS=2
  -v "$TASK_DIR/tests:/tests_src:ro"
  -v "$OUT_DIR:/logs/verifier"
)
if [ -n "$APPLY_SCRIPT" ]; then
  DOCKER_ARGS+=(-v "$APPLY_SCRIPT:/tmp/apply_ctrl.py:ro")
fi

docker "${DOCKER_ARGS[@]}" bmebench-b-bme-243-naturemethod-opendvp-an-experiment:verify bash -lc '
  set -euo pipefail
  cp -r /tests_src /tests
  chmod +x /tests/test.sh
  if [ -f /tmp/apply_ctrl.py ]; then
    python3 /tmp/apply_ctrl.py
  fi
  /tests/test.sh
'

echo "=== ${CTRL_NAME} ==="
cat "$OUT_DIR/reward.txt"
python3 - "$OUT_DIR/results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("counts:", d.get("counts"), "error:", d.get("error"))
for k, v in d.get("metrics", {}).items():
    print(f"  {k:12s} pooled={v['pooled']:.4f} (ceil {v['pooled_ceiling']:.4f}, pass={v['pooled_pass']}) "
          f"worst={v['worst']:.4f} (ceil {v['worst_ceiling']:.4f}, pass={v['worst_pass']}, {v['worst_regime']})")
PY

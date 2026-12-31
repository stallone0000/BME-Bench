#!/usr/bin/env bash
set -e
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-254-ieeejbhi-togs-gaussian-splatting-w/b-controls"
TESTS_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-254-ieeejbhi-togs-gaussian-splatting-w/tests"
IMG="bmebench-b-bme-254-ieeejbhi-togs-gaussian-splatting-w:verify"

for c in ctrl1_nop ctrl2_bypass ctrl3_r0_no_memory ctrl4_strong_const_ab ctrl5_ultra_perframe_b_const_a; do
  echo "=== Running $c ==="
  OUT="$CTRL_DIR/$c/out"
  rm -rf "$OUT" && mkdir -p "$OUT"
  docker run --rm --cpus=2 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    -v "$TESTS_DIR:/tests:ro" \
    -v "$CTRL_DIR/$c:/overlay:ro" \
    -v "$OUT:/logs/verifier" \
    "$IMG" bash -c '
      for f in /overlay/*; do
        [ -e "$f" ] || continue
        base=$(basename "$f")
        [ "$base" = "out" ] && continue
        cp -r "$f" /workspace/
      done
      /tests/test.sh
    '
  python3 - "$OUT/results.json" "$OUT/reward.txt" "$c" <<'PY'
import json, sys
res = json.load(open(sys.argv[1]))
rew = open(sys.argv[2]).read().strip()
t = res.get("timings", {})
print(f"[{sys.argv[3]}] reward={rew} counts={res['counts']} wall={t.get('total_wall_sec')}s rss={t.get('peak_rss_mib')}MiB")
for fam, info in res["families"].items():
    print(f"  {fam}: pass={info['pass']}/{info['total']} passed={info['passed']}")
if "pooled_cross_regime_sla" in res.get("metrics", {}):
    print("  Pooled metrics:")
    for m, d in res["metrics"]["pooled_cross_regime_sla"].items():
        print(f"    {m}: {d['value']:.6f} vs {d['ceiling']:.6f} ({d['headroom_pct']:+.2f}%)")
PY
done

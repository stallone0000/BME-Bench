#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-318-medicalimage-a-latent-ode-approach"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-318-medicalimage-a-latent-ode-approach/b-controls"
IMG="bmebench-b-bme-318-medicalimage-a-latent-ode-approach:verify"

python3 "$CTRL_DIR/make_controls.py"

for name in ctrl1_nop ctrl2_standalone_bypass ctrl3_decoupled_no_clocks ctrl4_strong_huber_joint ctrl5_strong_no_clock_mod; do
    OUT_DIR="$CTRL_DIR/out_${name}"
    rm -rf "$OUT_DIR"
    mkdir -p "$OUT_DIR"
    echo "=== Running control: $name ==="
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 \
        -e OMP_NUM_THREADS=2 \
        -e MKL_NUM_THREADS=2 \
        -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR/${name}_modules.py:/workspace/modules.py:ro" \
        -v "$OUT_DIR:/logs/verifier" \
        "$IMG" \
        bash /tests/test.sh
    REWARD=$(cat "$OUT_DIR/reward.txt")
    echo "Control $name -> reward=$REWARD"
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
c = d["counts"]
fams_fail = [k for k, v in d["families"].items() if v["fail"] > 0]
print("  counts: total=%s pass=%s fail=%s" % (c["total"], c["pass"], c["fail"]))
print("  failed_families (%d): %s" % (len(fams_fail), fams_fail))
if "summary" in d:
    s = d["summary"]
    if "pooled" in s:
        print("  elapsed=%ss rss=%sMiB hard_viol=%s" % (s.get("elapsed_sec"), s.get("peak_rss_mib"), s.get("hard_violations")))
        print("  pooled=%s" % (s["pooled"],))
        print("  max_regime=%s" % (s["max_regime"],))
    else:
        print("  summary=%s" % (s,))
' "$OUT_DIR/results.json"
done

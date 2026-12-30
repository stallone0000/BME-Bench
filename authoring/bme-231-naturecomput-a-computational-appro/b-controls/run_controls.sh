#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-231-naturecomput-a-computational-appro"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-231-naturecomput-a-computational-appro/b-controls"
IMG="bmebench-b-bme-231-naturecomput-a-computational-appro:verify"

python3 "$CTRL_DIR/gen_controls.py"

for name in ctrl1_nop ctrl2_standalone_bypass ctrl3_decoupled_l2 ctrl4_strong_2step_spatial ctrl5_strong_hard_detrend ctrl6_strong_huber_irls ctrl0_blind_independent_solver; do
    echo "============================================================"
    echo "Running control: $name"
    OUT_LOG="$CTRL_DIR/results_${name}"
    rm -rf "$OUT_LOG" && mkdir -p "$OUT_LOG"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR/$name/column.py:/workspace/column.py:ro" \
        -v "$CTRL_DIR/$name/network.py:/workspace/network.py:ro" \
        -v "$OUT_LOG:/logs/verifier" \
        "$IMG" bash /tests/test.sh
    python3 -c "
import json
d = json.load(open('$OUT_LOG/results.json'))
rw = open('$OUT_LOG/reward.txt').read().strip()
print(f'  reward={rw} counts={d[\"counts\"]}')
for fam, st in d['families'].items():
    if st['fail'] > 0:
        print(f'    FAIL family {fam}: {st[\"pass\"]}/{st[\"total\"]}')
if 'pooled' in d.get('metrics', {}):
    p = d['metrics']['pooled']
    w = d['metrics']['worst_condition']
    t = d['metrics']['timing']
    print(f'  timing: wall={t[\"wall_sec\"]}s (id={t[\"identify_sec\"]}s, rep={t[\"replay_sec\"]}s), rss={t[\"total_rss_mib\"]} MiB')
    print('  pooled:', {k: round(v, 4) for k, v in p.items()})
    print('  worst :', {k: round(v, 4) for k, v in w.items()})
"
done

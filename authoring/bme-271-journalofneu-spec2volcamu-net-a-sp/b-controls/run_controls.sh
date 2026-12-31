#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-271-journalofneu-spec2volcamu-net-a-sp"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-271-journalofneu-spec2volcamu-net-a-sp/b-controls"
IMG="bmebench-b-bme-271-journalofneu-spec2volcamu-net-a-sp:verify"

mkdir -p "$CTRL_DIR/out"

for name in nop standalone_bypass decoupled_naive strong_competent_baseline strong_shift_no_coh good_restore_naive_calibrate; do
    echo "=== Running wrong control: $name ==="
    OUT="$CTRL_DIR/out/$name"
    rm -rf "$OUT"
    mkdir -p "$OUT"
    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR/ctrl_${name}.py:/workspace/model.py:ro" \
        -v "$OUT:/logs/verifier" \
        "$IMG" bash /tests/test.sh
    python3 -c "
import json
d = json.load(open('$OUT/results.json'))
r = open('$OUT/reward.txt').read().strip()
print(f'  reward={r} counts={d[\"counts\"]} elapsed={d.get(\"summary\",{}).get(\"elapsed_sec\")}s rss={d.get(\"summary\",{}).get(\"peak_rss_mib\",{}).get(\"total\")} MiB')
if 'pooled' in d.get('summary', {}):
    p = d['summary']['pooled']
    h = d['summary']['pooled_headroom_pct']
    mr = d['summary']['max_regime']
    mh = d['summary']['max_regime_headroom_pct']
    for k in ['source','volume','structure','active','quiet']:
        print(f'    {k:10s}: pooled={p[k]:.4f} ({h[k]:+5.1f}%) | max_reg={mr[k]:.4f} ({mh[k]:+5.1f}%)')
    n_fail_reg = sum(1 for c in d['cases'] if c['id'].startswith('R') and not c['passed'])
    print(f'    failed_regimes={n_fail_reg}/12')
else:
    for c in d['cases']:
        if not c['passed']:
            print(f'    FAIL {c[\"id\"]}: {c[\"detail\"][:120]}')
"
done

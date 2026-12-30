#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-208-neurips-spera-spherical-prior-eeg"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls"
IMG="bmebench-b-bme-208-neurips-spera-spherical-prior-eeg:verify"

mkdir -p "$CTRL_DIR/logs"

for CTRL in nop standalone-bypass decoupled-static competent-rts-point competent-decoupled-kf-ffbs; do
    echo "=== Running control: $CTRL ==="
    TMP_WS="$(mktemp -d /tmp/ctrl_ws_${CTRL}_XXXXXX)"
    OUT_LOG="$CTRL_DIR/logs/$CTRL"
    rm -rf "$OUT_LOG" && mkdir -p "$OUT_LOG"
    cp -a "$TASK_DIR/environment/." "$TMP_WS/"
    python3 "$CTRL_DIR/apply_control.py" "$CTRL" "$TMP_WS"

    docker run --rm --cpus=2 \
        -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        -v "$TMP_WS:/workspace" \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$OUT_LOG:/logs/verifier" \
        "$IMG" bash /tests/test.sh

    rm -rf "$TMP_WS"
    python3 -c "
import json, pathlib
p = pathlib.Path('$OUT_LOG')
r = (p / 'reward.txt').read_text().strip()
d = json.loads((p / 'results.json').read_text())
c = d['counts']
summ = d.get('summary', {})
fams_failed = [k for k, v in d['families'].items() if not v.get('passed')]
print(f'CONTROL={\"$CTRL\":28s} reward={r} pass={c[\"pass\"]}/{c[\"total\"]} fail={c[\"fail\"]} elapsed={summ.get(\"elapsed_sec\")}s fams_failed={fams_failed}')
if 'pooled_scores' in summ:
    print('  pooled_scores:', summ['pooled_scores'])
"
done

#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="/data/shared/benchmarks/bme-bench/tasks/bme-144-bioinformati-souporcell3-robust-de"
CTRL_DIR="/data/shared/benchmarks/bme-bench/authoring/bme-144-bioinformati-souporcell3-robust-de/b-controls"
IMG="bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify"

cp "$TASK_DIR/environment/cluster.py" "$CTRL_DIR/ctrl1_nop/cluster.py"
cp "$TASK_DIR/environment/consensus.py" "$CTRL_DIR/ctrl1_nop/consensus.py"
cp "$CTRL_DIR/ctrl4_strong_competent/cluster.py" "$CTRL_DIR/ctrl5_strong_noburst/cluster.py"

for name in ctrl1_nop ctrl2_bypass ctrl3_decoupled ctrl4_strong_competent ctrl5_strong_noburst; do
    echo "=== Running control: $name ==="
    out="$CTRL_DIR/$name/verifier_out"
    rm -rf "$out"
    mkdir -p "$out"
    tamper_cmd=""
    if [[ "$name" == "ctrl2_bypass" ]]; then
        tamper_cmd='echo "// bypass" >> /workspace/engine.rs;'
    fi
    docker run --rm --cpus=2 --memory=4g \
        -v "$TASK_DIR/tests:/tests:ro" \
        -v "$CTRL_DIR/$name:/ctrl:ro" \
        -v "$out:/logs/verifier" \
        "$IMG" \
        bash -c "cp /ctrl/cluster.py /workspace/cluster.py && cp /ctrl/consensus.py /workspace/consensus.py && ${tamper_cmd} /tests/test.sh"
    echo "Reward ($name): $(cat "$out/reward.txt")"
    python3 -c "
import json
d = json.load(open('$out/results.json'))
print('Counts:', d['counts'])
print('Families:', {k: (v['pass'], v['total']) for k, v in d['families'].items()})
print('Summary:', d.get('summary', {}))
for c in d['cases']:
    if not c['pass']:
        print(f\"  FAIL [{c['family']}] {c['name']}: {c['detail']}\")
"
done

#!/usr/bin/env bash
set -euo pipefail

IMG="bmebench-b-bme-144-bioinformati-souporcell3-robust-de:verify"
TESTS="/data/shared/benchmarks/bme-bench/tasks/bme-144-bioinformati-souporcell3-robust-de/tests"
BASE="/data/shared/benchmarks/bme-bench/authoring/bme-144-bioinformati-souporcell3-robust-de/b-controls/r2"
OUT="$BASE/results"
mkdir -p "$OUT"

run_ctrl() {
    local name="$1"
    local dir="$2"
    local extra="${3:-}"
    local logdir="$OUT/$name"
    rm -rf "$logdir"
    mkdir -p "$logdir"
    echo "=== Running $name ==="
    if [[ "$extra" == "tamper_engine" ]]; then
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
            -v "$TESTS:/tests:ro" \
            -v "$logdir:/logs/verifier" \
            "$IMG" \
            bash -c 'echo "// tampered" >> /workspace/engine.rs && /tests/test.sh'
    else
        docker run --rm --cpus=2 \
            -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
            -v "$TESTS:/tests:ro" \
            -v "$dir:/ctrl:ro" \
            -v "$logdir:/logs/verifier" \
            "$IMG" \
            bash -c 'cp /ctrl/cluster.py /workspace/cluster.py && cp /ctrl/consensus.py /workspace/consensus.py && /tests/test.sh'
    fi
    python3 -c "
import json
d = json.load(open('$logdir/results.json'))
r = open('$logdir/reward.txt').read().strip()
fams = {k: f\"{v['pass']}/{v['total']}\" for k, v in d['families'].items()}
print(f'  RESULT $name: reward={r} counts={d[\"counts\"]} elapsed={d[\"metrics\"][\"elapsed_sec\"]}s rss={d[\"metrics\"][\"combined_rss_mib\"]}MiB')
print(f'  FAMILIES: {fams}')
fails = [c['name'] for c in d['cases'] if not c['passed']]
print(f'  FAILED ({len(fails)}): {fails[:12]}' + (' ...' if len(fails)>12 else ''))
"
}

run_ctrl "ctrl2b_tamper_engine" "" "tamper_engine"
run_ctrl "ctrl2a_standalone_bypass" "$BASE/ctrl2_standalone_bypass"
run_ctrl "ctrl4c_strong_naive_disc" "$BASE/ctrl4c_strong_naive_disc"
run_ctrl "ctrl3_decoupled_nomatch" "$BASE/ctrl3_decoupled_nomatch"
run_ctrl "ctrl4a_strong_exactmatch_nobh" "$BASE/ctrl4a_strong_exactmatch_nobh"
run_ctrl "ctrl4b_strong_hungarian_exactbh" "$BASE/ctrl4b_strong_hungarian_exactbh"
run_ctrl "ctrl5_r1_winner" "$BASE/ctrl5_r1_winner"

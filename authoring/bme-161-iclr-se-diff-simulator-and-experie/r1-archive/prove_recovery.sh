#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-161-iclr-se-diff-simulator-and-experie
archive=$(realpath "../../easy-pool/${id}__round-0")
trial=$(realpath ../../synth/harbor-jobs/bme-sol-bme-161-iclr-se-diff-sim-r0-a1-1798600787/bme-161-iclr-se-diff-simulator-a__i8ZzeNE)
out="$PWD/runs/r1/locked/archived_task"
mkdir -p "$out"
python3 a-controls/r0_winner/check_replay.py "$trial/agent/trajectory.json"
docker run --rm --network none --cpus 2 --memory=4g --memory-swap=4g \
    -v "$archive/tests:/tests:ro" -v "$archive/environment:/archived:ro" \
    -v "$PWD/a-controls:/controls:ro" -v "$out:/logs/verifier" "bmebench-a-$id:r1" bash -ec '
    cp -r /archived/. /workspace/
    bash /controls/r0_winner.sh
    timeout 600 bash /tests/test.sh
    ' >"$out/run.log" 2>&1
cat "$out/run.log"
python3 - "$trial/verifier/results.json" "$out/results.json" <<'PY'
import json,sys
archive,replay=[json.load(open(p)) for p in sys.argv[1:]]
assert replay['reward']==archive['reward']==1
assert archive['regime_metrics']==replay['regime_metrics']
assert archive['pooled_metrics']==replay['pooled_metrics']
print('All 72 archived regime measurements and six pooled measurements reproduced exactly.')
PY

#!/bin/bash
source "$(dirname "$0")/docker-env.sh"
trial=$(realpath ../../synth/harbor-jobs/bme-sol-bme-161-iclr-se-diff-sim-r1-a1-1798608009/bme-161-iclr-se-diff-simulator-a__wLGWbso)
archive=$(realpath "../../easy-pool/${id}__round-1")
out="$base/runs/r2/recovery"
mkdir -p "$out/utils"
(cd "$out" && python3 "$base/a-controls/r1_winner/recover.py" "$trial/agent/trajectory.json" && sha256sum -c "$base/a-controls/r1_winner/SHA256SUMS")
container_run -v "$archive/tests:/tests:ro" -v "$archive/environment:/archived:ro" \
    -v "$base/a-controls:/controls:ro" -v "$out:/logs/verifier" "$tag" bash -ec '
    cp -r /archived/. /workspace/
    bash /controls/r1_winner.sh
    timeout 600 bash /tests/test.sh
    ' >"$out/run.log" 2>&1
cat "$out/run.log"
python3 - "$trial/verifier/results.json" "$out/results.json" <<'PY'
import json,sys
archive,replay=[json.load(open(p)) for p in sys.argv[1:]]
assert replay['reward']==archive['reward']==1
assert archive['metrics']==replay['metrics']
print('Reproduced all Round 1 regime, pooled and boundary scores exactly.')
PY

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
id=bme-158-miccai-digs-dynamic-cbct-reconstru
c="$PWD/authoring/$id/a-controls"
docker run --rm --network none --cpus=2 --memory=4g --gpus all \
    -v "$PWD/tasks/$id/tests:/tests:ro" -v "$c:/evidence:ro" \
    "bmebench-a-$id:r1" bash -ec 'PYTHONPATH=/workspace:/tests python3 /evidence/regrade.py calibrated_winner/locked r0_winner/locked r0_winner/release strong_competent_baseline/locked decoupled_or_static/locked standalone_bypass/locked nop/locked oracle/release oracle/independent oracle/repeat-dev oracle/repeat-independent oracle/release-validation oracle/handoff-dev oracle/handoff-independent oracle/handoff-confirmation oracle/blind-acquisition r0_winner/scored strong_competent_baseline/scored decoupled_or_static/scored standalone_bypass/scored nop/scored oracle/scored-dev oracle/scored-independent oracle/scored-confirmation oracle/scored-validation oracle/scored-blind oracle/scored-holdout' > "$c/crosscheck.json"
python3 -c "import json; print([(k,v['release_reward']) for k,v in json.load(open('$c/crosscheck.json'))['runs'].items()])"

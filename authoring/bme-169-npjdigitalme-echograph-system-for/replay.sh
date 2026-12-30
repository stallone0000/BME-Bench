#!/bin/bash
set -eu
cd "$(dirname "$0")"
(cd a-controls/r1_winner && sha256sum -c SHA256SUMS)
./verify.sh replay
python3 - <<'PY'
import json
old=json.load(open(json.load(open('HARBOR-SOL62M-R1.json'))['attempts'][0]['trial_dir']+'/verifier/results.json'))
new=json.load(open('results/replay.json'))
assert new['counts']==old['counts'] and new['counts']['fail']==0
assert all(new['metrics'][k]==old['metrics'][k] for k in ('pooled','regimes'))
print("All archived losses reproduced exactly")
PY

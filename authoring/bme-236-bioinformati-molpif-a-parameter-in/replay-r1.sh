#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
archive=$(realpath "$a/../../easy-pool/$(basename "$a")__round-1")
(cd "$a/a-controls/r1_winner" && sha256sum -c sources.sha256)
TEST_DIR="$archive/tests" bash "$a/run-r2.sh" replay 'bash /controls/r1_winner/solve.sh; python3 smoke.py; bash /tests/test.sh'
cd "$a"
python3 - <<'PY'
import json
from pathlib import Path
x,y=[json.loads(Path(i).read_text()) for i in ['round1/harbor-winner.json','logs/r2/replay/results.json']]
assert Path('logs/r2/replay/reward.txt').read_text().strip()=='1.0'
assert x['counts']==y['counts'] and y['counts']['fail']==0
for k,v in x['metrics'].items():
    if 'sec' not in k and 'rss' not in k:
        assert v==y['metrics'][k],k
print("Non-timing, non-RSS metrics match the original Harbor receipt")
PY

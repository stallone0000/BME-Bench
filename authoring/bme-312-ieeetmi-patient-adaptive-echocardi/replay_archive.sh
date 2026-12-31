#!/bin/bash
# Run after building the Round 1 tag. The archive and candidate are read-only mounts.
set -euo pipefail
cd "$(dirname "$0")"
./run.sh 'cp /archive/*.py /archive/CONTRACT.md .; bash /private/a-controls/r0_winner/install.sh; bash /tests/test.sh; cat /logs/verifier/results.json' > round0/replay.log
python3 - <<'PY'
from pathlib import Path
import json
log=Path('round0/replay.log').read_text()
result=json.loads(log[log.index('{'):])
original=json.loads(Path('round0/harbor-winner.json').read_text())
for k in ['reward','counts','pooled_metrics','regime_metrics']:
    assert original[k]==result[k],k
print('Matched archived reward, counts, pooled and regime losses')
PY

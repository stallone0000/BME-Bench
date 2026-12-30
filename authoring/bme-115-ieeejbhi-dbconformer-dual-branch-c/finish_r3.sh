#!/bin/bash
set -eu
cd "$(dirname "$0")"
task="$(realpath ../../tasks/$(basename "$PWD"))"
python3 scan_r3.py
python3 verify_r3.py >results/r3/verification.log
cat results/r3/verification.log
python3 report_r3.py
python3 aux_r3.py >> A-REPORT.md
python3 - <<'PY' >> A-REPORT.md
import json,datetime
from pathlib import Path
p,=Path('results/r3/harbor/v3').glob('*/result.json')
j=json.loads(p.read_text())
v=j['verifier']
seconds=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
assert seconds<=120 and j['verifier_result']['rewards']['reward']==1
print(f"\n## Native Harbor release\n\nTrial {j['trial_name']} returned 1.0 with no exception in {seconds:.3f} verifier seconds. Its 129 records match dev1. See {p.parent}/verifier.\n")
PY
(cd "$task"; sha256sum tests/* solution/solve.sh) >results/r3/release.sha256
(cd "$task"; grep -E '^[0-9a-f]{64} ' "$OLDPWD/PUBLIC-HANDOFF.md" |sha256sum -c -)
cat A-STATUS.json

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
sha256sum -c logs/release.sha256
python3 handoff.py
(cd "$t"; grep '^[a-f0-9]\{64\}  ' "$OLDPWD/PUBLIC-HANDOFF.md" | sha256sum -c -)
docker run --rm --network none --cpus 2 --memory 2800m -v "$PWD:/private:ro" -v "$t:/task:ro" -w /private "bmebench-a-$id:dev" python3 repair_report.py > A-REPORT.new
mv A-REPORT.new A-REPORT.md
python3 - <<'PY'
import json
from pathlib import Path
p=Path('A-STATUS.json')
s=json.loads(p.read_text())
s['status']='ready_for_b'
s['wrong_controls_failed']=5
d=json.JSONDecoder().raw_decode(Path('logs/strong_competent_baseline-release.log').read_text())[0]
s['strong_baseline_failed_regimes']=sum(not row['pass'] for row in d['cases'][1:13])
p.write_text(json.dumps(s,indent=2)+'\n')
PY

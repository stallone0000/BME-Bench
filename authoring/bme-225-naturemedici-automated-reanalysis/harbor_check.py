"""Run the benchmark's native Docker preflight under a unique job label."""
import json
import sys
import time
from pathlib import Path

a = Path(__file__).resolve().parent
sys.path.insert(0, str(a.parents[1] / 'synth'))
from bme_harbor_gate import run_preflight

result = run_preflight(a.name, f'sql-repair-{time.time_ns()}')
(a/'repair/harbor.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
assert result['ok']

"""Reconstruct the solution by replaying only the reviewed workspace edits."""
from pathlib import Path
import json, sys
log, = Path(sys.argv[1]).glob('agent/sessions/*/*/*/*.jsonl')
calls=[json.loads(l)['payload'] for l in log.read_text().splitlines()]
edits=[p['input'] for p in calls if p.get('type')=='custom_tool_call']
for i in [3,4,9,12,20,24,26,28,31,33,35,38,39,41,46]:
    cmd=edits[i].split('cmd:`')[1].split('`')[0]
    cmd=cmd.replace(r"\\","\\")
    print(cmd.split('\npython3 /tmp/')[0].split('\npython3 smoke.py')[0].split('\ntail -75')[0].replace('/tmp/', './'))

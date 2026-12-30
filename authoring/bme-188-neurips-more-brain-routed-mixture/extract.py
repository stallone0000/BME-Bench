"""Extract the JSON block even if the Docker stderr timing line arrived late."""
import json, re
from pathlib import Path
r = Path(__file__).resolve().parent/'results/r2'
for log in r.rglob('*.log'):
    if not log.with_suffix('.json').exists():
        continue
    s = log.read_text()
    if '\nRESULTS\n' not in s: continue
    data=s.split('\nRESULTS\n',1)[1]
    data=re.sub(r'^(?:real|user|sys)\s+\d+m[\d.]+s\n?', '', data, flags=re.M)
    json.loads(data)
    if log.with_suffix('.json').read_text()!=data:
        print('Extracting', log.name)
        log.with_suffix('.json').write_text(data)

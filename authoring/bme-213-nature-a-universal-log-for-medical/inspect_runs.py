import json, sys
from pathlib import Path

for name in sys.argv[1:]:
    path = Path('evidence/repair') / (name+'.json')
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    print(name, result['elapsed_sec'], result['counts'])
    m = result['metrics']
    for label, row in [*m['regimes'].items(), ('pool',m['pooled'])]:
        print(label[:4], *[f'{v:.7f}' for v in row.values()])
    if m['pooled']:
        print('worst',*[f'{max(r[k] for r in m["regimes"].values()):.7f}' for k in m['pooled']])

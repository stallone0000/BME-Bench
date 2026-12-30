import json
from pathlib import Path
for p in Path(__file__).parent.glob('*.json'):
 if not p.stat().st_size:continue
 d=json.loads(p.read_text())
 print(p.name,d['counts'],d.get('failure'),d.get('peak_bytes'))
 if 'frames' not in d:continue
 for group in [d['cases'][-1:],d['cases'][18:24],d['cases'][:18]]:
    m=[max(x) for x in zip(*(c['values'] for c in group))]
    print([round(x,6) for x in m],[round(100*(1-x/y),2) for x,y in zip(m,group[0]['limits'])])

from stats import data
from pathlib import Path
import json
for p in sorted(Path(__file__).parent.glob('*/result.json')):
    if not p.stat().st_size or p.parent.name.startswith(('fit','fast','before')):continue
    c=json.loads(p.read_text())['cases']
    m=[(100*(1-x['error']/x['ceiling']),x['family'],x['name']) for x in c if 'error' in x]
    print(p.parent.name,c[-1]['seconds'],len(m),sum(h<0 for h,*_ in m))
    if m:
        print('minimum',sorted(m)[:3], 'pooled', [round(h,2) for h,*_ in m[-6:]])

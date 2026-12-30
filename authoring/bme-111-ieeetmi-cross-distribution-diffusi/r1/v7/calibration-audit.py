"""Report how the v7 gates transfer to retired acquisitions."""
from pathlib import Path
import json
from math import hypot
from statistics import mean
root=Path(__file__).resolve().parent.parent
def read(label):
    return json.loads((root/label/'results.json').read_text())['cases']
limits={('pooled' if c['family']=='pooled' else 'max',c['name']):c['limit']
        for c in read('v7/oracle_dev') if 'limit' in c}
for label in ['v2/oracle_fresh','v3/oracle_fresh','v4/oracle_fresh','v5/oracle_fresh','v6/oracle_fresh','v7/oracle_dev','v7/oracle_fresh']:
    data=[c['metrics'] for c in read(label) if 'metrics' in c]
    for s in data:
        if 'stripe' in s:
            s['calibration']=hypot(2*s['drift'],s['stripe'])
    margins={}
    for (scope,key),limit in limits.items():
        f=mean if scope=='pooled' else max
        margins[scope,key]=100*(1-f(d[key] for d in data)/limit)
    print(label,'min %.3f%% max %.3f%%'%(min(margins.values()),max(margins.values())),'outside window',[(g,round(v,2)) for g,v in margins.items() if v<15 or v>24])

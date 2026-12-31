"""Compare Docker results, including raw metrics from earlier calibration, to current contract."""
import json,sys,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
task=a.name
t=a.parents[1]/'tasks'/task
limits=json.loads((d/'limits.json').read_text())
def read(label):
    return json.loads((d/(label+'.json')).read_text())
def raw(label):
    return {r:[m['value'] for m in vals.values()] for r,vals in read(label).get('regime_metrics',{}).items()}
def margins(label):
    return {r:[100*(1-x/c) for x,c in zip(vals,limits[r])] for r,vals in raw(label).items()}
def failed(label):
    return [r for r,v in margins(label).items() if min(v)<0]
def metric_limits(label):
    return {r:[m['ceiling'] for m in vals.values()] for r,vals in read(label)['regime_metrics'].items()}
for label in sys.argv[1:]:
    result=read(label)
    print(label, result['counts'],result['reward'], result.get('elapsed_sec'),result.get('peak_rss_mib'))
    for r,v in margins(label).items():
        print(r,' '.join(f'{m:+6.2f}' for m in v))
    print('Failed metrics:',sum(m<0 for v in margins(label).values() for m in v), 'Rows:',failed(label))

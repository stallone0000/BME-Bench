"""Freeze before drawing the validation seed. Run from repository root."""
import json,hashlib,re
from pathlib import Path
d=Path(__file__).resolve().parent
t=d.parents[2]/'tasks'/d.parent.name
p=t/'environment/CONTRACT.md'
v=t/'tests/verify.py'
def metrics(run):
    return json.loads((d/(run+'.json')).read_text())['regime_metrics']
a,b=metrics('calibrate'),metrics('calibrate2')
rows={}
for r in a:
    goal=.815 if r=='Pooled' else .805
    vals=[(a[r][m]['value']+b[r][m]['value'])/(2*goal) for m in a[r]]
    rows[r]=tuple(round(x,5 if x<1 else 2) for x in vals)
    for trial in (a,b):
        print(r, [round(100*(1-m['value']/c),2) for m,c in zip(trial[r].values(),rows[r])])
table='\n'.join('| '+r+' | '+' | '.join(map(str,row))+' |' for r,row in rows.items())
assert 'TABLE' in p.read_text()
p.write_text(p.read_text().replace('TABLE',table))
s=v.read_text()
s=re.sub('^CEILINGS = .*', 'CEILINGS = '+json.dumps(rows,indent=4),s,flags=re.M)
s=re.sub('"CONTRACT.md": "[0-9a-f]+"','"CONTRACT.md": "'+hashlib.sha256(p.read_bytes()).hexdigest()+'"',s)
v.write_text(s)
(d/'limits.json').write_text(json.dumps(rows,indent=2)+'\n')

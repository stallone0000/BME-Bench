import json,hashlib,re,secrets
from pathlib import Path
d=Path(__file__).resolve().parent
t=d.parents[2]/'tasks'/d.parent.name
p=t/'environment/CONTRACT.md'
v=t/'tests/verify.py'
def metrics(run):
    return json.loads((d/(run+'.json')).read_text())['regime_metrics']
batches=[metrics(x) for x in ('calibrate','calibrate2','v1/validation1','v2/fresh1')]
rows={}
for r in batches[0]:
    goal=.814 if r=='Pooled' else .805
    vals=[]
    for m in batches[0][r]:
        x=[batch[r][m]['value'] for batch in batches]
        vals.append((min(x)+max(x))/(2*goal))
    rows[r]=tuple(round(x,5 if x<1 else 2) for x in vals)
    for trial in batches:
        print(r,[round(100*(1-m['value']/c),2) for m,c in zip(trial[r].values(),rows[r])])
table='\n'.join('| '+r+' | '+' | '.join(map(str,row))+' |' for r,row in rows.items())
s=(d/'v1/CONTRACT.md').read_text()
p.write_text(s[:s.index('| Sparse index')]+table+s[s.index('\n\nReward is'):])
s=(d/'v1/verify.py').read_text()
s=s[:s.index('CEILINGS =')]+'CEILINGS = '+json.dumps(rows,indent=4)+s[s.index('\nFIELDS_PER_REGIME ='):]
s=re.sub('"CONTRACT.md": "[0-9a-f]+"','"CONTRACT.md": "'+hashlib.sha256(p.read_bytes()).hexdigest()+'"',s)
v.write_text(s)
(d/'limits.json').write_text(json.dumps(rows,indent=2)+'\n')

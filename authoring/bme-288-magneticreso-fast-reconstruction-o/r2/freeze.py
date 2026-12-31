import json,sys,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
t=d.parents[2]/'tasks'/d.parent.name
data=[json.loads((d/(p+'.json')).read_text())['scores'] for p in sys.argv[1:]]
rows={}
for pop in ['Pooled']+list(k for k in data[0] if k!='Pooled'):
    groups=zip(*(r[pop].values() for r in data))
    limits=[]
    for v in groups:
        center=sum(v)/len(v)
        limit=center/(.82 if pop=='Pooled' else .803)
        assert max(v)/.849<=min(v)/.761,(pop,v)
        limit=min(max(limit,max(v)/.849),min(v)/.761)
        limits.append(float('%.4g'%limit))
    rows[pop]=limits
for i in range(5):
    assert rows['Pooled'][i] < sum(l[i] for k,l in rows.items() if k!='Pooled')/6
(d/'limits.json').write_text(json.dumps(rows,indent=2))
p=t/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('| Pooled |')]+''.join('| '+name+' | '+' | '.join(map(str,v))+' |\n' for name,v in rows.items())+s[s.index('\nCompare without rounding'):]
p.write_text(s)
p=t/'tests/verify_suite.py'
s=p.read_text()
s=s[:s.index('CEILINGS =')]+ 'CEILINGS = {\n'+''.join(f'    "{k}": {tuple(v)},\n' for k,v in rows.items())+'}\n\n'+s[s.index('PROBE_TIMEOUT_SEC ='):]
p.write_text(s)
print(rows)

"""Combine consecutive panel indices for each of the three calibration suites."""
import json,re
from pathlib import Path
data=[]
for n,first in [('dev','preflight/dev'),('calib','measure2'),('hold','preflight/unseen')]:
    def result(d):
        return json.loads(Path(d,'results.json').read_text())
    a,b=result(first),result(f'add-{n}/logs')
    keys=list(a['metrics']['pooled'])
    regs=list(a['metrics'])[:-1]
    metrics={}
    for r in regs:
        rows=[x['metrics'] for x in a['cases']+b['cases'] if x['family']==r]
        assert len(rows)==19
        metrics[r]={k:sum(z[k] for z in rows)/19 for k in keys}
    metrics['pooled']={k:sum(metrics[r][k] for r in regs)/len(regs) for k in keys}
    data.append(metrics)
Path('calibration-metrics.json').write_text(json.dumps(data,indent=2))
caps={}
for r in data[0]:
    caps[r]={}
    for k in keys:
        v=[x[r][k] for x in data]
        target=.817 if r=='pooled' else .805
        cap=round((sum(v)/3)/target,6)
        cap=max(cap,round(max(v)/.847,6))
        cap=min(cap,round(min(v)/.763,6))
        caps[r][k]=cap
        print(r,k,cap,*(round((1-y/cap)*100,3) for y in v))
        assert all(.76<=x/cap<=.85 for x in v)
t=Path('../../../tasks',Path.cwd().parent.name)
rows='\n'.join('| '+r+' | '+' | '.join(map(str,v.values()))+' |' for r,v in caps.items())
p=t/'tests/sim.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS =')]+'LIMITS = '+json.dumps(caps,indent=4)+'\n\n'+s[s.index('# Each row'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(re.sub(r'LIMIT_ROWS|\| wash .*?\| pooled [^\n]+',rows,s,flags=re.S))

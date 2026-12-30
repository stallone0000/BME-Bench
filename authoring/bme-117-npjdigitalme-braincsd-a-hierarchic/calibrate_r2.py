"""Estimate per-condition operating points on pilots only. No validation inputs."""
from pathlib import Path
import json, math, statistics, sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pilots=['pilot-dev','pilot-other','pilot-third']
def values(name):
    cases=json.loads((a/'r2-evidence'/name/'results.json').read_text())['cases']
    return {(c['family'],c['name']):c['error'] for c in cases if 'error' in c}
data=[values(label) for label in pilots]
assert all(len(d)==42 for d in data)
table=[]
for z in [f'R{i:02}' for i in range(1,7)]+['Pooled']:
    row=[z]
    for j in 'Retained Censored Run Windows Change Cohort'.split():
        v=[d[z,j] for d in data]
        mean=statistics.mean(v)
        ratio=.818 if z=='Pooled' else .798
        ceil=max(mean/ratio, max(v)/.842)
        ceil=math.ceil(ceil*1e6)/1e6
        print(z,j,' '.join('%.5f'%x for x in v),'cv %.2f'%(statistics.stdev(v)/mean*100),'slack',' '.join('%.2f'%(100*(1-x/ceil)) for x in v))
        row.append(f'{ceil:.6f}')
    table.append(row)
if '--apply' in sys.argv:
    (t/'tests/limits').write_text(''.join(' '.join(row)+'\n' for row in table))
    p=t/'environment/CONTRACT.md'
    s=p.read_text()
    start=s.index('| Regime |')
    p.write_text(s[:s.index('\n',s.index('\n',start)+1)+1]+''.join('| '+' | '.join(row)+' |\n' for row in table)+s[s.index('\nThe score is binary.'):])

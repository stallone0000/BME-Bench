from pathlib import Path
import json,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def data(run):
    r=json.loads((a/'logs/r2'/run/'results.json').read_text())
    print(run,r['runtime'])
    assert r['families']['hard_constraints']['fail']==0
    v=r['metrics']
    return [v['pooled'],*v['regimes'].values()]
sets=[data(name) for name in sys.argv[1:]]
names=list(sets[0][0])
assert len(sets[0])==5
limits=[]
for i,rows in enumerate(zip(*sets)):
    lim={}
    for m in names:
        vals=[r[m] for r in rows]
        center=(max(vals)+min(vals))/2
        lim[m]=round(center/(.815 if not i else .80),6)
        print(i,m,*(f'{v:.7f}' for v in vals),lim[m],*(f'{100-100*v/lim[m]:.2f}%' for v in vals))
    limits.append(lim)
(a/'ceilings.json').write_text(json.dumps(limits,indent=2)+'\n')

import json,hashlib,math
from pathlib import Path
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
for line in Path('PUBLIC-HANDOFF.md').read_text().split('''```text
''')[1].split('```')[0].splitlines():
 h,p=line.split()
 assert hashlib.sha256((t/p).read_bytes()).hexdigest()==h
table=[list(map(float,r.split('|')[2:-1])) for r in (t/'environment/CONTRACT.md').read_text().split('| Scope |')[1].splitlines()[2:7]]
pool,ordinary,bank,pickup,combined=table
for name in ['dev1','dev2','fresh1','fresh2','check1','check2','blind1','blind2','strong_competent_baseline','decoupled_or_static']:
 final=not name.startswith(('fresh','check'))
 prefix='final_' if final else 'release_'
 report=json.loads((a/'results/r4'/(prefix+name)/'results.json').read_text())
 previous=json.loads((a/'results/r4'/(('release_' if final else '')+name)/'results.json').read_text())
 values=report['families']
 for group in values:
    if previous and group not in ('resources','pooled'):
        assert values[group]['windows']==previous['families'][group]['windows']
 groups=[g for g in values if g not in ('resources','pooled')]
 assert len(groups)==12
 for i,k in enumerate(groups+['pooled']):
    sessions=groups if k=='pooled' else [k]
    windows=[r for g in sessions for r in values[g]['windows']]
    assert len(windows)==6*len(sessions)
    assert all(r['decision']==(abs(r['clean'])<3 or r['clean']*r['margin']>0) for r in windows)
    for j,c in enumerate([x for x in report['cases'] if x['family']==k and 'value' in x]):
        v=math.sqrt(math.fsum(r['squared'][j] for r in windows)/len(windows))
        b=(pool if i==12 else combined if i==11 else pickup if i>=8 else bank if i==4 else ordinary)[j]
        if final or k!='pooled':assert c['limit']==b
        assert math.isclose(v,c['value'],rel_tol=1e-13) and c['pass']==(v<=b)
 print(name,'checked aggregation, decision signs and limits')

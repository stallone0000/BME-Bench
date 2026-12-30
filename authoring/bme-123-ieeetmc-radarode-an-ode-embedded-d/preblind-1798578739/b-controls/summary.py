import json,glob
from pathlib import Path
b=Path(__file__).resolve().parent
for name in ['oracle','nop','standalone-bypass','static','archived','strong','unclipped']:
    path=b/name/'results.json'
    if name in ['oracle','nop']:
        m=list((b.parents[2]/'synth/b-verify-jobs'/(b.parent.name+'-'+name)).glob('*/verifier/results.json'))
        if not m: continue
        path=m[0]
    r=json.loads(path.read_text())
    print(name,r['counts'])
    if r['counts']['total']!=174:continue
    rows=r['cases']
    for f in r['families']:
        a=[round(c['value'],7) for c in rows if c['family']==f and 'value' in c]
        if a: print(f,a,sum(not c['pass'] for c in rows if c['family']==f))
    points=[c for c in rows if 'guards' in c]
    print('guard',sum(c['pass'] for c in points),max(c['rss_kib'] for c in points),[fn(c['guards'][i] for c in points) for i,fn in enumerate([max,min,min,max])])

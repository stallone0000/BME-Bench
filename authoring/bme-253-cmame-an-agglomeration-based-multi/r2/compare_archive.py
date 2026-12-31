from pathlib import Path
import json
p=Path(__file__).resolve().parent
src=next(p.parents[2].glob("synth/harbor-jobs/*253-cmame*r1-a1-1798708721/*EGfbK5a/verifier/results.json"))
a=json.loads(src.read_text())
b=json.loads((p/'archive.log').read_text().split('\n',2)[2])
assert a['reward']==b['reward']==1 and a['counts']==b['counts']
def metrics(report):
    return {(v['family'],v['name']):v['value'] for v in report['cases'] if 'value' in v}
x,y=map(metrics,(a,b))
assert len(x)==54 and x.keys()==y.keys()
delta=max(abs(x[k]-y[k]) for k in x)
print(a['counts'],b['reward'],len(x),delta)
assert delta<1e-12

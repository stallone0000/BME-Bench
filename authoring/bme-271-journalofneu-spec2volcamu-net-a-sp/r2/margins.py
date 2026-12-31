import json, sys, ast
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
def read(name):
    return json.loads((a/'r2-runs'/name/'results.json').read_text())
scoring = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((t/"tests/scoring.py").read_text()).body if isinstance(n,ast.Assign)}
metrics = scoring['METRIC_ORDER']
pooled = scoring['POOLED_LIMITS']
regime = scoring['REGIME_LIMITS']
def worst(d):
    return {m:max(r[m] for r in d['metrics']['regimes'].values()) for m in metrics}
def margin(value,limit):
    return 100*(1-value/limit)
def bindings(d):
    for label,vals,limits in [('Pooled',d['metrics']['pooled'],pooled),('Worst',worst(d),regime)]:
        for m in metrics:
            yield label,m,vals[m],limits[m],margin(vals[m],limits[m])
if __name__=='__main__':
    for name in sys.argv[1:]:
        d=read(name)
        print(name,d['reward'],d['elapsed_sec'])
        for key,r in list(d['metrics']['regimes'].items())+[('pooled',d['metrics']['pooled']),('worst',worst(d))]:
            print(key,*(f'{margin(x,(pooled if key=="pooled" else regime)[m]):.2f}' for m,x in r.items()))

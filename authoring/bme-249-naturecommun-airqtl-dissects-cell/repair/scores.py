"""Check the actual reward, unrounded regime, pool and worst values."""
import json
import math
import statistics
import sys
from pathlib import Path
root = Path(__file__).resolve().parent
task = root.parents[2]/'tasks'/root.parent.name
rows = [l.split('|') for l in (task/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('|')][-6:]
metrics = ['aligned_location','shared_nonzero','restricted','reversed','null_both','spurious_state_diff']
limits = dict(zip(metrics,[(float(r[2]),float(r[3])) for r in rows]))
def load(name):
    r=json.loads((root/(name+'.json')).read_text())
    if name != 'harbor-before':
        reward=float((root/(name+'.log')).read_text().splitlines()[-1])
        assert reward == float(all(c['pass'] for c in r['cases']))
        r['reward']=reward
    return r
def data(r):
    return {c['name']: c['metrics'] for c in r['cases']}
def cohorts(r):
    return {c['name']: c['metrics'] for c in r['cases'] if set(c['metrics'])==set(metrics)}
def check(name):
    r=load(name)
    print(name, r['counts'])
    cases=data(r)
    assert len(cohorts(r))==24
    for metric in metrics:
        scores=[]
        for group in [f for f in r['families'] if f.startswith('regime_')]:
            v=[c['metrics'][metric] for c in r['cases'] if c['family']==group and metric in c['metrics']]
            assert len(v)==4
            scores.append(statistics.mean(v))
        for kind, val, limit in zip(('pool','worst'), (statistics.mean(scores),max(scores)),limits[metric]):
            c=cases[kind+'_'+metric]
            assert abs(c[kind]-val)<1e-12 and limit==c['limit']
            assert abs(c['headroom_pct']-100*(1-val/limit))<1e-10
            print(f'{metric} {kind} {val:.6f} {c["headroom_pct"]:.2f}%')
    print(r['cases'][-2]['detail'],r['cases'][-1]['detail'])
    return r
if __name__=='__main__':
    for name in sys.argv[1:]:
        check(name)

import numpy as np
import sys, pathlib
sys.path.insert(0,'/tests')
from phantom_sim import make_regime_schedule, REGIME_SPECS, generate_movie
from metrics import replay_and_score_movie, REGIME_CEILINGS, POOLED_CEILINGS
from collections import Counter
import ast
panels=(31947207,489583751)+ast.literal_eval(pathlib.Path('/audit/validation.seed').read_text())
seeds=set()
for idx,fixture in enumerate(REGIME_SPECS):
    for panel in panels:
        entries=sum(make_regime_schedule(idx,panel),[])
        assert set(Counter((s,c) for s,c,_ in entries).values())=={96}
        for s,c,k in entries:
            assert k not in seeds
            seeds.add(k)
        for s,c,k in entries[:8]:
            m=generate_movie(np.random.default_rng(k),fixture,s,c)
            rgb,xy,confidence,radius,probe,displacement=m['record']
            n=(c-1)*s+1
            assert m['truth'].shape==(8*s+1,2)
            assert rgb.shape==(n,128,128,3) and xy.shape==(n,2) and confidence.shape==(n,)
            assert radius.shape==displacement.shape==(24,8*s+1,2) and probe.shape==(25,21,3)
            assert np.array_equal(np.rint(m['truth'][:n:s]),xy[::s])
print(len(seeds),'unique scoring seeds. Prefix boundaries, shapes and keyframes passed across 128 samples.')
limits=[POOLED_CEILINGS]+list(REGIME_CEILINGS.values())
rows=[l for l in pathlib.Path('CONTRACT.md').read_text().splitlines() if l.startswith('| ')][1:]
assert len(rows)==len(limits)==5
for row,limit in zip(rows,limits):
    assert [float(v) for v in row.split('|')[2:-1]]==[limit[k] for k in ['ade','landing','advance','velocity','acceleration','brier']]
assert all(lim < np.mean([x[k] for x in limits[1:]]) for k,lim in limits[0].items())
print('All 30 limits match. No pooled ceiling implied by regime checks.')
# Independent 4-step rightward rollout, then expert one pixel behind/ahead.
truth=np.column_stack([100+np.arange(5),np.full(5,10)])
trace=np.zeros((4,10),np.float32)
trace[:,2]=100
trace[:,9]=1/1263
guidance=np.zeros((4,2),np.float32)
for miss,advance,landing in [(0,0,0),(-1,2,1),(1,1,3)]:
    target=truth.copy()
    target[2:,0]+=miss
    scores,chk=replay_and_score_movie(truth[1:],trace,guidance,truth[0],target,1,2)
    assert chk['ok']
    assert abs(scores['advance']-advance)<.001 and abs(scores['landing']-landing)<.001
    assert abs(scores['ade']-abs(miss))<.001
    assert abs(scores['brier']-(.5 if miss==-1 else 0))<.001
for index,val in [(9, .051),(9,.02),(2,np.nan)]:
    bad=trace.copy()
    bad[1,index]=val
    _,chk=replay_and_score_movie(truth[1:],bad,guidance,truth[0],truth,1,2)
    assert not chk['ok']
print('Asymmetric lead and shortfall, Brier including idle, replay and rejection tests passed.')

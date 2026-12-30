"""Independent contract/implementation checks on all 72 readouts."""
import itertools, sys, collections
from pathlib import Path
import numpy as np
sys.path[:0] = ['/tests','/workspace']
import hidden_suite as h, verify as v, bridge
assert Path('engine.rs').read_bytes() == Path('/tests/trusted_engine.rs').read_bytes()
assert Path('bridge.py').read_bytes() == Path('/tests/trusted_bridge.py').read_bytes()
assert v.sha256_file('bridge.py') == v.EXPECTED_BRIDGE_SHA256
assert v.sha256_file('engine.rs') == v.EXPECTED_ENGINE_SHA256
doc = Path('CONTRACT.md').read_text()
for name,limits in h.CAPS.items():
    line, = [l for l in doc.splitlines() if l.startswith('| '+name+' |')]
    assert list(map(float,line.split('|')[2:-1])) == list(limits.values()), name
specs = h.build_experiment_specs()
assert len({s.seed for s in specs}) == 24
assert collections.Counter(s.regime for s in specs) == dict.fromkeys(h.REGIME_ORDER,6)
rng = np.random.default_rng(889)
for s in specs:
    e=h.ExperimentSession(s)
    disc, sing, donor = e.build_discovery()
    assert (~sing).sum()==round(s.n*s.rate)
    assert np.bincount(donor[sing],minlength=s.k).min()>=26
    k,m,w=s.k,s.m,s.l//2
    keep=None
    old=disc
    for lane in range(1,5):
        q,truth,db,sd,pairs=e.generate_lane(lane,keep)
        assert all(np.array_equal(q[n][:w],old[n][w:]) for n in ('freq','het','ambient'))
        old=q
        d=q['alt']+q['ref']
        assert d.shape==(m,2*w) and d.max()<=4 and (d.reshape(m,2,w)>0).sum(2).min()>=12
        if keep is not None:
            assert not d[:,np.setdiff1d(np.arange(w),keep)].any()
        assert db.sum()==2*round(m//2*q['prior'])
        assert (pairs[db,0]<pairs[db,1]).all()
        mapping=rng.permutation(k)
        idx=np.empty(m,int)
        idx[~db]=mapping[sd[~db]]
        code={p:i for i,p in enumerate(itertools.combinations(range(k),2),k)}
        idx[db]=[code[tuple(sorted(p))] for p in mapping[pairs[db]]]
        grouped=np.sort(idx.reshape(-1,2,5),axis=-1)
        assert np.array_equal(grouped[:,0],grouped[:,1])
        point=np.eye(k*(k+1)//2)[idx]
        assert not any(v.compute_lane_errors(truth[np.argsort(mapping)],point,truth,db,sd,pairs,mapping,k).values())
        p=rng.dirichlet(np.ones(k*(k+1)//2),m)
        g=rng.random((k,2*w)) if lane>1 else np.full((k,2*w),.5)
        z,keep=bridge.retain(q,g,p)
        assert np.array_equal(keep,sorted(range(w),key=lambda j:-np.var(g[:,w+j]))[:2*w//3])
        drop=np.setdiff1d(np.arange(w),keep)
        D=d[:,w:].astype(float)
        V=1/(1+q['burst']*np.maximum(0,D-1))
        for key,x in [('count',q['alt'][:,w:]),('total',D)]:
            y=np.einsum('ih,ij,ij->hj',p[:,:k],V,x)
            y[:,drop]=0
            assert not z[key][:,w:].any()
            assert np.allclose(z[key][:,:w],y)
            assert np.all(z[key].sum(0)[:w]<=(V*x).sum(0)+1e-8)
        assert np.all(z['count']<=z['total']+1e-8)
        p[:,:k]=0.
        p/=p.sum(1,keepdims=True)
        assert all(not np.any(x) for x in bridge.retain(q,g,p)[0].values())
print('PASS: all caps, digests, 24 discoveries, 96 rolling assays, barcode event counts, active targets, evidence conservation, scoring')

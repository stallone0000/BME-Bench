"""Private formula/coverage checks, independent of solver accuracy."""
import sys, itertools, re
from pathlib import Path
import numpy as np
sys.path[:0]=['/tests','/workspace']
import hidden_suite as h
import verify as v
import bridge
from collections import Counter
caps = {}
for line in Path('CONTRACT.md').read_text().splitlines():
    if line.startswith('| ') and line.count('|') == 7 and line.split('|')[1].strip() != 'Group':
        parts = [s.strip() for s in line.split('|')[1:-1]]
        caps[parts[0]] = tuple(map(float,parts[1:]))
assert caps==dict(v.REGIME_CAPS,Pooled=tuple(v.POOLED_CAPS.values()))
assert len({c['seed'] for c in h.EXPERIMENTS})==18
assert Counter(c['family'] for c in h.EXPERIMENTS)==dict.fromkeys(v.REGIME_CAPS,3)
rng=np.random.default_rng(358)
for cfg in h.EXPERIMENTS:
    e=h.generate_experiment(cfg)
    k,n,l,m=cfg['k'],cfg['n'],cfg['l'],cfg['m']
    assert 16<=k<=24 and 1500<=n<=2300 and 1024<=l<=1216 and l%2==0 and 640<=m<=960
    assert .05<=e['rho']<=.15 and 0<=e['rate']<=.22
    assert e['disc_is_dub'].sum()==round(n*cfg['rate'])
    assert np.bincount(e['disc_d1'][~e['disc_is_dub']],minlength=k).min()>=26
    assert e['disc_alt'].shape==(n,l) and (e['disc_alt']+e['disc_ref']).max()<=4
    assert ((e['disc_alt']+e['disc_ref'])>0).sum(1).min()>=12
    w=l//2
    for i,pair in enumerate(itertools.combinations(range(k),2),k):
        assert v.pair_col_index(*pair,k)==i==v.pair_col_index(*pair[::-1],k)
    for epoch in range(4):
        old={s:e[s][...,w:].copy() for s in ('geno','freq','het','ambient')}
        q=h.next_panel(e,epoch)
        assert all(np.array_equal(e[s][...,:w],x) for s,x in old.items())
        assert all(np.all((q[s]>0)&(q[s]<1)) for s in ('freq','het','ambient'))
        assert .25<=q['burst']<=.65 and .17<=q['minor']<=.27 and .2<=q['prior']<=.36
        assert (e['read_d1']!=e['read_d2']).all()
        assert e['read_is_dub'].sum()==round(m*q['prior'])
        d=q['alt']+q['ref']
        assert d.shape==(m,l) and d.dtype==np.uint8 and d.max()<=4
        assert (d.reshape(m,2,w)>0).sum(2).min()>=12
        P=rng.dirichlet(np.ones(k*(k+1)//2),m)
        z=bridge.transfer(q,P)
        D=d[:,w:].astype(float)
        V=1/(1+q['burst']*np.maximum(0,D-1))
        for key,x in [('count',q['alt'][:,w:]),('total',D)]:
            assert not z[key][:,w:].any()
            assert np.allclose(z[key][:,:w],np.einsum('ih,ij,ij->hj',P[:,:k],V,x))
            assert np.all(z[key].sum(0)[:w]<=(V*x).sum(0)+1e-8)
        assert np.all(z['count']<=z['total']+1e-8)
        P[:,:k]=0.
        P/=P.sum(1,keepdims=True)
        assert all(not np.any(x) for x in bridge.transfer(q,P).values())
        # Known profile permutation must give zero error for point-mass predictions.
        mapping=rng.permutation(k)
        P.fill(0)
        for i,(a,b,dub) in enumerate(zip(e['read_d1'],e['read_d2'],e['read_is_dub'])):
            idx=v.pair_col_index(mapping[a],mapping[b],k) if dub else mapping[a]
            P[i,idx]=1
        assert not any(v.score_readout(e['true_dosage'][np.argsort(mapping)],P,mapping,e).values())
print('PASS: all caps, 18 discovery and 72 rolling assays, transfers, conservation, orientation, grading')

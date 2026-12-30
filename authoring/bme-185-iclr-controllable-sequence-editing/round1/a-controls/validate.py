"""Independent checks for the observation physics, immutable prefixes and derivatives."""
import numpy as np
import itertools
from hidden_cohorts import study,assay,REGIMES
from inverse import rollout,instrument,decode,BOOK
from model import load_model
net=load_model()
rng=np.random.default_rng(6392)
peak=conservation=0.
for r in range(len(REGIMES)):
    old=None
    for b,truth in study(net,51091,r):
        u,y,alt,o=truth
        if old is not None:
            for key,prev in old.items():
                sub=b[key][tuple(slice(size) for size in prev.shape)]
                np.testing.assert_equal(sub,prev)
            for field in ['factor','mix','bias','slope']:
                assert not b[field][:,:old[field].shape[1],old[field].shape[2]:].any()
        old=b
        np.testing.assert_allclose(b['mix'].sum(2),1.)
        assert np.array_equal(b['channel'][::2],b['channel'][1::2])
        assert np.array_equal(b['exchange'][::2],b['exchange'][1::2])
        # Pairwise outlet sum equals the sum at zero exchange on every row.
        levels=np.exp(assay(b,y))
        chambers=np.exp(assay(dict(b,exchange=np.zeros_like(levels)),y))
        conservation=max(conservation,abs((levels-chambers).reshape(len(y)//2,2,-1).sum(1)).max())
        assert conservation<1.e-12
        for path,w in [(y,u),(alt,u*b['keep'])]:
            assert .20<path.min() and path.max()<4
            assert np.max(np.abs(path-rollout(net,b,w,False)))<1e-12
        part={k:v[:6].copy() for k,v in b.items()}
        w=u[:6]
        y0,J=rollout(net,part,w,True)
        l,G=instrument(part,y0,J)
        assert abs(l-assay(part,y0)).max()<1e-12
        dv=rng.normal(size=w.shape)
        def h(q): return assay(part,rollout(net,part,q,False))
        fd=(h(w+1.e-6*dv)-h(w-1.e-6*dv))/2.e-6
        pred=(G@dv.reshape(3,-1).repeat(2,0)[...,None])[...,0]
        peak=max(peak,abs(pred-fd).max())
        assert peak<1.e-6
B=rng.normal(size=(4,18,8))
H=B.transpose(0,2,1)@B
g=rng.normal(size=(4,8))
S=np.array(list(itertools.product(BOOK,repeat=2))).reshape(-1,8)
a=g@S.T-.5*((S@H)*S).sum(axis=2)
weights=np.exp(a-a.max(axis=1,keepdims=True))
err=abs(decode(H,g)-weights@S/weights.sum(axis=1,keepdims=True)).max()
assert err<1e-10
print('30 releases, both paths, immutable prefixes OK')
print('maximum conservation residual',conservation)
print('maximum centered directional derivative residual',peak)
print('maximum two-bridge exact mean residual',err)

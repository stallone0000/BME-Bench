"""Independent checks for the observation physics, immutable prefixes and derivatives."""
import numpy as np
import itertools
from hidden_cohorts import study,assay,REGIMES
from inverse import rollout,instrument,decode,BOOK
from model import load_model
net=load_model()
rng=np.random.default_rng(6392)
peak=conservation=0.
for seed,r in itertools.product([51091,51092],range(len(REGIMES))):
    old=None
    for b,truth in study(net,seed,r):
        u,y,alt,states,route=truth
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
        conservation=max(conservation,assay(b,y,route,True))
        np.testing.assert_array_equal(states[::2],states[1::2])
        assert (states.reshape(-1,4).sum(1)==0).all()
        assert np.all(abs(states)==1.)
        assert np.all(np.triu(b['factor'],1)==0)
        assert np.all(b['mix']>=0)
        assert b['calendar'].dtype==np.int64 and b['channel'].dtype==np.int64
        for path,w in [(y,u),(alt,u*b['keep'])]:
            assert .20<path.min() and path.max()<4
            assert np.max(np.abs(path-rollout(net,b,w,False)))<1e-12
        part={k:v[:6].copy() for k,v in b.items()}
        w=u[:6]
        y0,J=rollout(net,part,w,True)
        l,G=instrument(part,y0,J,route[:3])
        assert abs(l-assay(part,y0,route[:3])).max()<1e-12
        if seed==51091 and r==0:
            shared=[]
            for bits in itertools.product(range(2),repeat=4):
                rr=route[:3].copy()
                rr[:,-4:]=bits
                a1,j1=instrument(part,y0,J,rr,shared)
                a2,j2=instrument(part,y0,J,rr)
                np.testing.assert_array_equal(a1,a2)
                np.testing.assert_array_equal(j1,j2)
                np.testing.assert_allclose(a1,assay(part,y0,rr),rtol=0,atol=1e-12)
        dv=rng.normal(size=w.shape)
        def h(q): return assay(part,rollout(net,part,q,False),route[:3])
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
mean,energy=decode(H,g)
err_e=abs(energy+2*np.log(np.exp(a).sum(1))).max()
assert err_e<1e-10
print("maximum exact energy residual",err_e)
err=abs(mean-weights@S/weights.sum(axis=1,keepdims=True)).max()
assert err<1e-10
print('36 releases, both paths, immutable prefixes OK')
print('maximum conservation residual',conservation)
print('maximum centered directional derivative residual',peak)
print('maximum two-bridge exact mean residual',err)

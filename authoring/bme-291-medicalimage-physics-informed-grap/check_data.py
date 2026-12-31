"""Independent contract checks over both evaluation populations."""
from run_verifier import generate_case, REGIMES, SEED, CASES_PER_REGIME
import numpy as np
import sys
from types import SimpleNamespace
for base in (SEED,int(sys.argv[1])):
    max_err, max_norm, count = 0.,0.,0
    for idx,cfg in enumerate(REGIMES.values()):
        rng=np.random.default_rng([base,cfg["seed"]])
        for i in range(CASES_PER_REGIME):
            payload,u = generate_case(rng, cfg)
            d=SimpleNamespace(**payload)
            assert d.fold.shape==(2100,2)
            assert (d.section[d.fold]==d.section[:,None]).all()
            assert not d.wall[d.fold[~d.wall]].any()
            assert ((d.fold[~d.wall]!=np.flatnonzero(~d.wall)[:,None])).all()
            assert d.measure.shape==d.magnitude.shape==(2100,2,3)
            assert all(v.dtype in (np.float64,np.int64,np.bool_) for v in vars(d).values() if isinstance(v,np.ndarray))
            k=d.section
            assert np.array_equal(k//5,d.slab)
            assert (np.bincount(k[d.wall])==24).all() and (np.bincount(k[~d.wall])==60).all()
            assert np.allclose(np.bincount(k,d.area),np.pi*d.radius**2,rtol=1e-13,atol=1e-18)
            assert not d.area[d.wall].any() and (d.area[~d.wall]>0).all()
            assert np.linalg.det(d.axes)>0 and np.allclose(d.axes.T@d.axes,np.eye(3))
            assert np.allclose((d.pos@d.axes)[:,2]-(d.pos@d.axes)[:,2].mean(),d.z[k])
            assert np.allclose(np.linalg.norm(d.normal,axis=1),d.wall)
            assert np.array_equal(d.edge_index[0],np.repeat(np.arange(2100),13))
            assert not (d.edge_index[0]==d.edge_index[1]).any()
            assert np.min(np.diff(np.sort(d.edge_index[1].reshape(-1,13)),axis=1))>0
            assert .3<=d.venc<=.47 and .85<=d.high<=1.1
            assert .30<=d.gain.min()<=d.gain.max()<=.95 and .1<=d.sigma.min()<=d.sigma.max()<=.21
            missing=np.isnan(d.measure)
            assert np.array_equal(missing,np.isnan(d.magnitude)) and (missing==missing[:,:,:1]).all()
            assert missing[d.wall].all() and missing[~d.wall].all(axis=(1,2)).any()
            valid=~missing
            V=np.broadcast_to(np.array([d.venc,d.high])[None,:,None],d.measure.shape)
            assert np.all(-V[valid]<=d.measure[valid]) and np.all(d.measure[valid]<V[valid])
            assert np.all(d.magnitude[valid]>=0)
            assert not u[d.wall].any()
            max_err=max(max_err,abs(np.bincount(k,d.area*(u@d.axes[:,2]))/d.flux-1).max())
            max_norm=max(max_norm,np.linalg.norm(u,axis=1).max())
            count+=1
    assert max_err<1.e-12 and max_norm<=2.25
    print(base,count,'max reference relative flux error',max_err,'max reference speed',max_norm)

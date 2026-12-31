"""Private plant invariants. Use an independent diagnostic draw, no solver."""
from pathlib import Path
import sys, numpy as np, collections
a=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(a.parents[1]/'tasks'/a.name/'tests'))
import phantom as ph
seen_count=collections.Counter()
detector=ph.detector
tracking=ph.tracking
def check_detector(rng,sigma,strength):
    q=detector(rng,sigma,strength)
    assert np.allclose(np.linalg.norm(q,axis=2).flatten(),sigma)
    cov=q@q.transpose(0,2,1)
    assert np.linalg.eigvalsh(cov).min()>0
    seen_count['RGB blocks']+=len(cov)
    return q
def check_tracking(rng,count,activity,fixed,seen):
    cal,meas=tracking(rng,count,activity,fixed,seen)
    assert len(fixed)==2 and 4<=count<=7
    x=cal.reshape(-1,10,3)
    x=x-np.median(x,axis=0)
    size=np.linalg.norm(x,axis=2)
    assert np.all((size<1e-8)|((size>=18)&(size<=43)))
    y=meas.reshape(-1,10,3)
    inds=np.flatnonzero(np.linalg.norm(y,axis=(0,2))>0)
    assert len(inds)==count and max(inds)<8 and set(fixed)<=set(inds)
    assert np.all(np.linalg.matrix_rank(y.transpose(1,0,2)[inds])==1)
    for i in range(10):
        hits=(size[:,i]>1).sum()
        if i in fixed:
            z=x[:,i]
            cross=z-np.outer(z@fixed[i],fixed[i])
            n=((size[:,i]>1)&(np.linalg.norm(cross,axis=1)<1e-8)).sum()
            assert (2<=n<=4 if seen else 12<=n<=20) and 3<=hits-n<=8
            seen_count['sparse returns' if seen else 'initial edges']+=1
        elif i in inds:
            assert 15<=hits<=28
        else:
            assert 3<=hits<=8
    return cal,meas
ph.detector=check_detector
ph.tracking=check_tracking
for spec,streams in ph.generate_suite(120019133,n_streams=2):
    for pairs in streams:
        assert len(pairs)==12
        for p in pairs:
            for key in ('L_meas','M_meas','E_meas','X_cal','p_meas'):
                assert np.max(abs(p[key].mean(0)))<1e-10
            assert abs(np.std(p['p_meas'])-1)<1e-12
            assert abs(p['a'][1:24:3].mean()-1)<1e-12
            assert np.all(p['a']>=0) and not np.any(p['a'][24:])
            seen_count['pairs']+=1
print('Plant invariants passed',dict(seen_count))

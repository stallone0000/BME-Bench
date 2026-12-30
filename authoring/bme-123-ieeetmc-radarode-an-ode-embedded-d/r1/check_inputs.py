import numpy as np, hashlib, phantom
from phantom import session,NAMES,SESSIONS

def check(seed):
    phantom.SEED=seed
    digest=hashlib.sha256()
    for k in range(len(NAMES)):
        for j in range(SESSIONS):
            state=np.zeros(2)
            epochs=list(session(k,j))
            assert len(epochs)==4
            for x,q,h,truth in epochs:
                assert x.shape[0]==50 and q.shape==(50,1600) and h.shape==(2,2,50,65)
                assert np.array_equal(epochs[0][2],h)
                assert (h[:,:,:,[0,-1]]==0).all()
                norm=np.linalg.norm(h[:,0],axis=(1,2))
                assert (norm>=71).all() and (norm<=76).all()
                assert truth.shape==(12,3)
                r,s,d=truth.T
                assert np.max(abs(truth[:,1:]))<=1
                assert 90<=r[0]<=135 and 125<=x.shape[1]-r[-1]<=160
                assert np.min(np.diff(r))>=108 and np.max(np.diff(r))<=235
                for a in (x,q,h,truth):
                    assert a.dtype==np.float64 and np.isfinite(a).all()
                    digest.update(a.tobytes())
    print('seed',seed,'sessions',len(NAMES)*SESSIONS,'digest',digest.hexdigest())
check(phantom.SEED)
check(245720242)

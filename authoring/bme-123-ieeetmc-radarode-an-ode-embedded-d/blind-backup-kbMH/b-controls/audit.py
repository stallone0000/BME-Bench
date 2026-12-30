import numpy as np,sys,hashlib
sys.path.insert(0,'/tests')
from phantom import record,NAMES
digest=hashlib.sha256()
for k in range(12):
    for j in range(9):
        x,q,h,y=record(k,j)
        n=x.shape[1]
        assert x.shape==(50,n) and q.shape==(50,1600) and h.shape==(2,2,50,65) and y.shape==(32,3)
        for a in (x,q,h,y):
            assert a.dtype==np.float64 and np.isfinite(a).all()
            digest.update(a.tobytes())
        assert np.max(abs(y[:,1:]))<=1
        r=y[:,0]
        assert 90<=r[0]<=135 and 125<=n-r[-1]<=160
        assert np.diff(r).min()>=105-1e-10 and np.diff(r).max()<=235+1e-10
        for b in range(2): assert 70<=np.linalg.norm(h[b,0])<=76
print('108 records verified', digest.hexdigest())

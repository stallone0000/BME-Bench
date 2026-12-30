import sys
sys.path.insert(0,'/tests')
from phantom import record,REGIMES
import numpy as np
for k,name in enumerate(REGIMES):
    for j in range(9):
        (x,q,h),y=record(k,j)
        n=x.shape[1]
        assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in (x,q,h,y))
        assert x.shape==(50,n) and q.shape==(50,1600) and h.shape==(2,2,50,65)
        norms=np.linalg.norm(h[:,0],axis=(1,2))
        assert min(norms)>=70 and max(norms)<=76
        r=y[:,0]
        assert y.shape==(32,3) and abs(y[:,1:]).max()<=1
        assert 90<=r[0]<=135 and 125<=n-r[-1]<=160 and 105<=min(np.diff(r))<=max(np.diff(r))<=235
    print(name,9)

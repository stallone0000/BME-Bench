from signals import record,names
import numpy as np
for k,f in enumerate(names):
    for i in range(9):
        (x,q,h),y=record(k,i)
        n=x.shape[1]
        assert all(a.dtype==float and np.isfinite(a).all() for a in (x,q,h,y))
        assert x.shape==(50,n) and q.shape==(50,1600) and h.shape==(2,2,50,65) and y.shape==(32,3)
        assert np.max(np.abs(y[:,1:]))<=1
        r=y[:,0]
        assert 90<=r[0]<=135 and 125<=n-r[-1]<=160
        assert min(np.diff(r))>=105-1e-10 and max(np.diff(r))<=235+1e-10
    print(f,'9/9')

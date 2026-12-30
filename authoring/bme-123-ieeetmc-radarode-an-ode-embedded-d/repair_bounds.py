from pathlib import Path
import numpy as np
for file in ['/tests/phantom.py','/fresh/phantom.py']:
    ns={}
    exec(Path(file).read_text(),ns)
    for family in ns['REGIMES']:
        for rep in range(9):
            (x,q,h,k),y=ns['simulate'](family,rep)
            n=x.shape[1]
            assert (x.shape,q.shape,h.shape,k,y.shape)==((50,n),(50,1600),(2,2,50,65),32,(32,3))
            assert all(z.dtype==np.float64 and np.isfinite(z).all() for z in (x,q,h,y))
            r=y[:,0]
            assert 90<=r[0]<=135 and 125<=n-r[-1]<=160
            assert np.max(abs(y[:,1:]))<=1
            assert np.diff(r).min()>=105-1e-10 and np.diff(r).max()<=235+1e-10
    print(file,'108/108 valid')

import sys
sys.path.insert(0,'/tests')
import phantom as gen
import numpy as np
from collections import Counter
counts=Counter()
spans={}
def check(k,x):
    lo,hi=spans.get(k,(1e9,-1e9))
    spans[k]=(min(lo,float(np.min(x))),max(hi,float(np.max(x))))
for i in range(160):
    counts.update(gen.groups(i))
    epochs=list(gen.session(i))
    assert len(epochs)==4
    for (x,q,k,n),truth in epochs:
        assert n==12 and x.shape[0]==50 and q.shape==(50,1600) and k.shape==(2,2,50,65)
        assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in [x,q,k,truth])
        assert np.all(k[..., [0,-1]]==0) and np.array_equal(epochs[0][0][2],k)
        for key,data,low,high in [('norm',np.linalg.norm(k[:,0],axis=(1,2)),71,76),('start',truth[0,0],90,135),('end',x.shape[1]-truth[-1,0],125,160),('RR',np.diff(truth[:,0]),108,235),('controls',truth[:,1:],-1,1)]:
            check(key,data)
            assert np.min(data)>=low-1e-10 and np.max(data)<=high+1e-10
print(counts,spans)

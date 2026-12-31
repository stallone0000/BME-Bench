import sys,time
sys.path[:0]=['/workspace','/tests','/legacy']
import survival as s, numpy as np
from backbone import MultimodalSurvivalLearner
from generator import generate_center, REGIMES
import regimes
net=MultimodalSurvivalLearner()
def trace(fun):
    def run(*args):
        start=time.time()
        r=fun(*args)
        print(fun.__name__,round(time.time()-start,3),end=' ')
        if fun.__name__=='biology': print(r[1].shape, np.sqrt(r[2]), r[3],end=' ')
        if fun.__name__=='characterize': print([np.median(m[3])**.5 for m in r[2]],np.linalg.norm(r[2][0][1]-r[2][1][1]),end=' ')
        return r
    return run
for name in ['biology','characterize','pilot','adapt','decode']:
    setattr(s,name,trace(getattr(s,name)))
for i in range(2):
    for j in [2,0,3,1]:
        if i:
            d=regimes.generate_center(regimes.REGIME_SPECS[j],0,net)
            c,l,x,z,fa,fo=d.central_panel,d.local_panel,d.x_local,d.z_true,d.fault_mask,d.focal_mask
        else:
            ds=generate_center(REGIMES[j],0,net)
            c,l,x,z,fa,fo=[ds[k] for k in ('central','local','x','z','fault_mask','focal_mask')]
        print(i,j)
        y=s.restore_joint(c,l,x)
        e=abs(y-z)
        print([np.nanmean(e[m]) for m in (~(fa|fo),fa,fo&~fa)],np.sum(e[fo&~fa]>.8),np.sum(fo&~fa&np.isfinite(z)))

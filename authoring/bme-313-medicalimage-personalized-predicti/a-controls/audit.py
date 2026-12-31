from phantoms import cohort,shape
from metrics import errors
from scan import scan
import numpy as np
for seed in (313,41369021):
    mins=[np.inf]*3
    small=1e6
    for _,args,y,v in cohort(seed):
        d=scan(*args)
        assert all(np.all(np.isfinite(x)) for x in args)
        assert d.xyz.shape==(*shape,3)
        assert d.phi.min()>=.005 and d.phi.max()<=1
        assert d.P.min()>=.1 and d.P.max()<=1
        assert v.min()>=0 and v.max()<=1
        assert (errors(y,y,v,v,d.phi)==0).all()
        w=v*d.phi
        mins=np.minimum(mins,[((w[1]>y[5])&(d.phi>=.5)).sum(),((w[1]>y[6])&(d.phi>=.5)).sum(),(w[2]>.01).sum()])
        small=min(small,np.linalg.norm(w[0]))
    print(seed,mins,small)
    assert min(mins)>0 and small>0

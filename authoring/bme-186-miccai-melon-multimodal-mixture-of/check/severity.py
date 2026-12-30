import sys
sys.path.insert(0,'/tests')
import verify_monitor as v
import numpy as np
for offset in map(int,sys.argv[1:]):
    for name,family,seed,cfg in v.REGIMES:
        s,r,y,n,e,g=v.generate_shift(cfg,seed+470000+offset)
        act=(e[:,1:]>.85)&(e[:,:-1]>.85)&~g[:,1:]&~g[:,:-1]
        x=s.reshape(-1,3)
        m=g.ravel()
        baseline=np.stack([np.interp(np.where(m)[0],np.where(~m)[0],z[~m]) for z in x.T],axis=1)
        print(offset,name,np.abs(np.diff(s,axis=1)[act]).mean(),np.sqrt(np.mean((x[m]-baseline)**2)),flush=True)

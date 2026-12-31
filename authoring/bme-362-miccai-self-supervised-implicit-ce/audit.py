import numpy as np
from phantom import case,DENSE,REGIMES
from metric import assess
import torch
torch.set_num_threads(1)
assert len(DENSE)==97
worst=np.zeros(6)
for seed in (5031,4004893560,3525143174):
    for i in range(len(REGIMES)):
        for j in range(3):
            scan, truth=case(seed,i,j)
            raw,valid,m0,f,nav,cal,sd=scan
            assert np.max(m0)<=1.5 and np.min(m0)==0
            assert len(f) in (21,29,39) and np.all(np.diff(f)>0) and np.all(np.isin(f,DENSE))
            p,t,clean=truth
            a=p.copy()
            a[m0==0]=0
            err=assess(scan,truth,(a,t))
            worst=np.maximum(worst,err)
            assert (err<1e-9).all(),err
            if i==0 and j==0:
                for change in ['exterior','bounds','pose','nan','sum','shape']:
                    q,b=a.copy(),t.copy()
                    if change=='exterior': q[0,0,1]=1
                    if change=='bounds': q[m0>0,5]=.8
                    if change=='pose': b[0]+=1
                    if change=='nan': q[2,2,3]=np.nan
                    if change=='sum': q[m0>0,:4]=[.8,.13,.10,.2]
                    if change=='shape': q=q[:,:,:5]
                    try:
                        assess(scan,truth,(q,b))
                    except ValueError:
                        continue
                    raise RuntimeError(change)
print('108 truth roundtrips, hard constraint mutations OK',worst)

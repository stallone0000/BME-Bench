import drift, calibration, numpy as np, torch
rng=np.random.default_rng(60914)
for name,(idx,_),*args in drift.REGIMES:
    err=[]
    for i in range(250):
        _,h,m,s,t=drift.acquire(rng,idx,torch.zeros(2,24))
        p=calibration.calibrate(h,m,s)
        e=(p-t).numpy().reshape(2,-1)
        err.append(np.mean(np.vstack((e,e.sum(0)))**2,axis=1)**.5)
    print(name,np.mean(err,0),np.max(err,0),np.median(err,0),flush=True)

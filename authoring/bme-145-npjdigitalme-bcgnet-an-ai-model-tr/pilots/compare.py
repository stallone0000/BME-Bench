import sys,numpy as np
sys.path.insert(0,'/task/solution')
import v1,recovery
from phantom import case
for i in (3,4,7,11):
 for j in range(12):
    obs,truth,_=case(91186,i,j)
    x,p=recovery.unmix(obs['pad'].astype(float),obs['witness'].astype(float),obs['preload'])
    h=recovery.cardiac_wave(x)
    x2,h2=recovery.refine(x,h,p,obs['witness'])
    def hrerr(h):
        y=recovery.signal.resample_poly(h,1,10)
        rate,_=recovery.transfer(truth['breath_bandpass'],y)
        e=(rate-truth['heartbeat'])[40:-40]
        return np.mean(e**2)**.5,max(abs(e)),np.argmax(abs(e))/4+10
    err=hrerr(h2)
    if err[1]>.4: print(i,j,hrerr(h),err,flush=True)

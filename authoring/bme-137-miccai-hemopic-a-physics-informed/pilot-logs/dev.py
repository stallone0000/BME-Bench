import time,sys
sys.path[:0]=['/workspace','/tests']
from phantom import *
from pipeline import *
for i in range(12):
    start = time.perf_counter()
    data,(art,p,c,m) = make(108034,i)
    a=recover_input(data)
    fit=fit_scan(data,a)
    sec = time.perf_counter()-start
    s,z,_ = simulate(data,a,fit)
    err=np.mean(abs(np.log(fit[...,:4]/p[...,:4])),(0,1))
    shape=np.mean(abs(fit[...,4:]-p[...,4:]),(0,1))
    print(i,round(sec,2), np.round(np.r_[err,shape,np.mean(abs(np.log(m/z)),(0,1)),np.mean(np.linalg.norm(c-s,axis=-1)/np.linalg.norm(c,axis=-1),axis=(0,1))],5),flush=True)

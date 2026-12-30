import sys,time
sys.path[:0]=['/tests','/workspace']
import verify_monitor as v
import numpy as np
import preprocess as p
import model
m=model.Monitor().eval()
raw=v.mechanical_path
aligned=[]
def record(S,R,gains,rng):
    import copy
    r=copy.deepcopy(rng)
    n=len(S)
    d=r.integers(0,4,n//600)+r.uniform(.1,.9,n//600)
    t=np.arange(n)-np.repeat(d,600)
    aligned.append(np.column_stack([np.interp(t,np.arange(n+1)-1,np.r_[0.,u],left=0.) for u in R.T]))
    return raw(S,R,gains,rng)
v.mechanical_path=record
sync=p.synchronize
def measure(y,r):
    start=time.time()
    z=sync(y,r)
    diff=np.sqrt(np.mean((z-np.array(aligned)) .reshape(-1,1800)**2,1))
    print('sync',time.time()-start,np.percentile(diff,[50,95,99,100]),'miss',sum(diff>.004),flush=True)
    return z
p.synchronize=measure
for i in map(int,sys.argv[1:]):
    aligned.clear()
    name,fam,seed,cfg=v.REGIMES[i]
    S,R,Y,n,env,lmask=v.generate_shift(cfg,seed+470000+811375193)
    z=measure(Y,R)
    clean,axis,load=p.estimate(Y,z,n)
    def hf(q):
        v=np.diff(q.reshape(-1,600,3),2,axis=1)
        return np.nanmedian(np.linalg.norm(v,axis=2),axis=1)
    dev=hf(clean)
    print("resid",np.percentile(dev,[50,90,95,99,100]),np.percentile(hf(S),[95,100]))
    diff=np.sqrt(np.mean((z-np.array(aligned)).reshape(-1,1800)**2,1))
    for j in np.flatnonzero(diff>.003):
        row=j//12
        a=(j%12)*600
        t=np.arange(a,a+600)
        def get_lag(u):
            x=np.array([np.mean((u[row][a+5:a+600]-R[row,t[5:]-k])**2) for k in range(5)])
            j=np.argmin(x[:-1]+x[1:])
            return j+np.sqrt(x[j])/(np.sqrt(x[j])+np.sqrt(x[j+1]))
        print(i,row,a,'truth',get_lag(aligned),'est',get_lag(z),diff[j],dev[j],flush=True)

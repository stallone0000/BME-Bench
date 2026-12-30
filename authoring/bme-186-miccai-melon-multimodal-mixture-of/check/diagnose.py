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
    S,R,Y,n,env,lmask=v.generate_shift(cfg,seed+470000)
    start=time.time()
    X,A,D,P=m(Y,R,n)
    ast,dst=v.ref_A(S),v.ref_D(S)
    pst=v.ref_P(ast,dst,m.fusion)
    err=v.compute_shift_metrics(X,A,D,P,S,ast,dst,pst,env,lmask)
    print(name,time.time()-start,err,flush=True)
    e=np.sqrt(np.mean((X-S)**2,axis=2))
    print('largest',np.percentile(e,[90,99,99.9,100]),np.unravel_index(np.argmax(e),e.shape),flush=True)

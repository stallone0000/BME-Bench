import sys,time
sys.path[:0]=['/workspace','/tests','/solution']
from cohort import *
from importlib import import_module
inv=import_module(sys.argv[1]).invert
results=[]
start=time.monotonic()
for k in range(12):
    s,t=generate(np.random.default_rng([int(sys.argv[2]),k]),k)
    z=inv(s)
    a,b=replay(s,z[:,:16],0),replay(s,z[:,16:32],1)
    metrics=[]
    for i in range(1,5):
        w=z[:,32].reshape((-1,)+(1,)*(t[i].ndim-1))
        p=a[i]*(1-w)+b[i]*w
        r=p-t[i]
        if i==1:
            dice=2*((p>.25)&(t[i]>.25)).sum(1)/((p>.25).sum(1)+(t[i]>.25).sum(1))
        for v in ([r[:,0],r[:,1:]] if i==4 else [r]):
            metrics.append(np.sqrt(np.mean(v.reshape(len(v),-1)**2,1)).mean())
    results.append(metrics)
    print(k,np.round(metrics,6),dice.min(),round(time.monotonic()-start,1),flush=True)
print('mean',np.mean(results,0),'max',np.max(results,0))

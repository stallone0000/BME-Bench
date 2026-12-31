import time,sys,json,resource
import numpy as np
from suite import phantom, REGIMES
import helpers
from pipeline import features,validate

POOL=np.array([.2,.1,.2,.25,.3,.4])
CAP=POOL*1.5
HARD=np.array([5.,4.])

def evaluate(c,y):
    if not open("/workspace/helpers.py","rb").read().startswith(open("/private/core.txt","rb").read()):
        raise ValueError("core modified")
    r = validate(helpers.recover({k:v.copy() for k,v in c.items()}), c)
    f = features(r,c)
    ref = features(y,c)
    d = r-y
    grad = np.mean(abs(np.roll(d,1,2)-d))
    scores = [np.mean(abs(d)),grad]+[np.mean(abs(x-t)) for x,t in zip(f,ref)]
    hard = [abs(d).max(),(np.minimum(f[0],0)-np.minimum(ref[0],0)).max()]
    return np.array(scores+hard)

def main(seed, count):
    start=time.monotonic()
    groups=[]
    worst=np.zeros(2)
    for g in range(len(REGIMES)):
        batch=np.array([evaluate(*phantom(seed,g,i)) for i in range(count)])
        groups.append(batch[:,:6].mean(0))
        worst=np.maximum(worst,batch[:,6:].max(0))
        print(g,np.round(groups[-1],5),np.round(batch[:,6:].max(0),4),round(time.monotonic()-start,2),flush=True)
    pooled=np.mean(groups,0)
    passed=np.all(pooled<=POOL) and np.all(groups<=CAP) and np.all(worst<=HARD)
    print(json.dumps(dict(seed=seed,count=count,pooled=pooled.tolist(),
        groups=np.array(groups).tolist(),hard=worst.tolist(),reward=float(passed),
        sec=time.monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak=open('/sys/fs/cgroup/memory.peak').read().strip())))
if __name__=='__main__':
    try:
        main(*map(int,sys.argv[1:]))
    except Exception as e:
        print(json.dumps(dict(reward=0.,error=repr(e))))
        raise

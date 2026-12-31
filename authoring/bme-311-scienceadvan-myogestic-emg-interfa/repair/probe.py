import numpy as np, sys, time
sys.path[:0]=['/workspace','/tests','/legacy']
from pipeline import Session
from run_verifier import _empty_acc,_accumulate_wearer_metrics,generate_wearer_episode
from phantom import subject
def metric(t):
    return np.round(np.sqrt(t[:,0]/t[:,1]),5)
seed=int(sys.argv[1])
start=time.time()
results=[]
for g in map(int,sys.argv[2:] or range(12)):
    acc=_empty_acc()
    for w in range(4):
        if seed<0:
            mains,c,y,l,z=subject(-seed,g,w)
        else:
            e=generate_wearer_episode(g,w,seed)
            mains,c,y,l,z=[e[k] for k in ('mains_hz','cal_frames','cal_targets','live_frames','live_targets')]
        s=Session(mains,c,y)
        p=np.array([s.step(bytes(f))[1] for f in l])
        _accumulate_wearer_metrics(acc,p,z)
    results.append(np.array(list(acc.values())))
    print(g,metric(results[-1]),round(time.time()-start,1),flush=True)
print('pooled',metric(sum(results)),'worst',np.max(list(map(metric,results)),axis=0))

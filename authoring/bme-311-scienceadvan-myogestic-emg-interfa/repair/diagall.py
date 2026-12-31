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
        p=[]
        print(g,w,s.pipe.model.common)
        m=s.pipe.model
        for i,f in enumerate(l):
            p.append(s.step(bytes(f))[1])
            if np.max(abs(p[-1]-z[i]))>.33: print(i, np.round(z[i],2), np.round(p[-1],2),m.shift,round(m.floor*1e6),m.mask.sum(),round(m.gain.std(),3))
        p=np.array(p)
        _accumulate_wearer_metrics(acc,p,z)
    results.append(np.array(list(acc.values())))
    print(g,metric(results[-1]),round(time.time()-start,1),flush=True)
print('pooled',metric(sum(results)),'worst',np.max(list(map(metric,results)),axis=0))

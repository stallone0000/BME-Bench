import sys,time
sys.path[:0]=['/tests','/workspace']
import numpy as np, acquire as a,engine
import os
a.SEED=int(os.environ.get("SEED",a.SEED))
start=time.monotonic()
scores=[]
for i in range(a.COUNT//a.STEPS):
    seq=engine.Sequence()
    prev=0
    for raw,truth,diag in a.series(i):
        frame=seq.frame(raw)
        packed=engine.estimate(frame)
        init,res=engine.replay(frame,packed)
        seq.commit(raw,packed)
        values,prev=a.measure(raw,truth,init,res,prev)
        print(i,int(raw['epoch']),np.round(values,6),np.round(np.max(abs(packed[-22:]-truth[-2])),5),flush=True)
        scores.append(values)
    print('time',time.monotonic()-start,flush=True)
s = np.array(scores)
print(s.mean(0),s.reshape(len(a.REGIMES),-1,6).mean(1),s.max(0))

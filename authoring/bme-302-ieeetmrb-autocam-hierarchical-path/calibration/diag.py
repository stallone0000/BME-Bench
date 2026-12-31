from phantom import scene
from score import evaluate
from solverSimulator import Replay
import numpy as np,sys,time
start=time.monotonic()
allm=[]
for k in (9,10):
    rows=[]
    for j in range(int(sys.argv[1])):
        obs,p,n = scene(k,j,int(sys.argv[2]))
        q=Replay().stepSimulator(obs)
        m,c=evaluate(q,obs,p,n)
        if max(c.values())>1e-8: print('FAIL',k,j,{a:round(float(b),7) for a,b in c.items() if b>1e-8})
        print(k,j,np.round(m**[.5,.5,.5,.5,1],4),flush=True)
        rows.append(m)
    allm.append(np.mean(rows,0))
    print(k,np.round(allm[-1]**[.5,.5,.5,.5,1],5),round(time.monotonic()-start,2),flush=True)
print('avg',np.mean(allm,0)**[.5,.5,.5,.5,1])

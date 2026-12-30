from phantom import make,PROFILES
from metrics import measure
from sde_lib import reconstruct
import numpy as np, time, sys
start=time.monotonic()
scores=[]
for g in range(len(PROFILES)):
    per=[]
    for r in range(int(sys.argv[1])):
        s,t=make(g,r,int(sys.argv[2]))
        x,p=reconstruct(**s)
        per.append(measure(s,t,x,p))
    scores.append(np.mean(per,0))
    print('%2d'%g,np.round(scores[-1],6),'pose',round(np.mean(abs(t[-1]-p)),3),round(time.monotonic()-start,2),flush=True)
print('avg',np.mean(scores,0),'max',np.max(scores,0))

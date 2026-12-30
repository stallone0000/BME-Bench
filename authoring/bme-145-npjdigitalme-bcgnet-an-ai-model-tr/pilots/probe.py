import numpy as np, time,sys
from phantom import case
sys.path.insert(0,'/task/solution')
import recovery
for i in range(12):
    t=time.time()
    obs,c,lab=case(18215,i,0)
    t1=time.time()
    f,h,s=recovery.force(**obs)
    hr,b=recovery.transfer(f,h)
    vals=[]
    for v,truth in zip((hr,b,f,h,s),c.values()):
        d=len(v)//300*10
        vals.append(np.mean((v[d:-d]-truth[d:-d])**2)**.5)
    print(i,np.round(vals,6),round(t1-t,2),round(time.time()-t1,2),flush=True)

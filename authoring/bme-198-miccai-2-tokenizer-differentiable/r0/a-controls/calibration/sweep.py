from core import *
from phantom import make
from codec.reader import patches
import time, sys
import oracle, strong_competent_baseline as strong
results=[]
for i in range(12):
    hu,sp,q,g=make(i,int(sys.argv[1]))
    x=patches(hu,sp).numpy().reshape(-1,8)
    start=time.time()
    fit=Fit(x,q.numpy(),g.numpy(),[.008,.005,.005,.004])
    solver={'s':strong,'o':oracle}[sys.argv[2]]
    opts=[solver.run(fit,j,1440) for j in range(3)]
    a,m=min(opts,key=lambda t:fit.eval(t[0]@x,t[1])[0])
    if solver==oracle:
        a,m=oracle.run(fit,0,1440,(a,m))
    values=fit.eval(a@x,m,True)*1e3
    print(i,round(time.time()-start,3),*np.round(values,5),flush=True)
    results.append(values)
print(np.mean(results,axis=0),np.max(results,axis=0))

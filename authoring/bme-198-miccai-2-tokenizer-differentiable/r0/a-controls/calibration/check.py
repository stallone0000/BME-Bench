from phantom import make
from codec.reader import patches
from codec.svr import Fit, calibrate
import time,sys
import numpy as np
results=[]
for i in range(12):
    hu,sp,q,g=make(i,int(sys.argv[1]))
    x=patches(hu,sp)
    start=time.time()
    fit=Fit(x.numpy().reshape(-1,8),q.numpy(),g.numpy(),[.008,.005,.005,.004])
    f,m=calibrate(x,q,g,24)
    values=fit.eval(f.softmax(1).numpy()@fit.x,m.numpy(),True)*1e3
    print(i,round(time.time()-start,3),*np.round(values,5),flush=True)
    results.append(values)
print(np.mean(results,axis=0),np.max(results,axis=0))

from codec.svr import *
from codec.reader import patches
from phantom import make
from threadpoolctl import threadpool_limits
import time
with threadpool_limits(limits=1,user_api='blas'):
    for i in [2,10,6,0]:
        hu,sp,q,g=make(i,15984)
        x=patches(hu,sp).numpy().reshape(-1,8)
        fit=Fit(x,q.numpy(),g.numpy(),[.008,.005,.005,.004])
        for j in range(10):
            t=time.time()
            a,m=run(fit,j,1200)
            print(i,j,round(time.time()-t,2),round(1000*fit.eval(a@x,m)[0],3),np.round(fit.eval(a@x,m,True)*1e3,3),flush=True)

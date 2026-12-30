from core import *
from phantom import make
from codec.reader import patches
import time, sys
import oracle, strong_competent_baseline as strong
for i in map(int,sys.argv[1:]):
    hu,sp,q,g = make(i,15984)
    x = patches(hu,sp).numpy().reshape(-1,8)
    fit = Fit(x,q.numpy(),g.numpy(),[.007,.006,.0045,.005])
    for solver in [strong,oracle]:
        for seed in [0,1]:
            start = time.time()
            a,m = solver.run(fit,seed,2400 if solver==oracle else 1200)
            print(i,solver.__name__,seed,round(time.time()-start,3),fit.eval(a@x,m)[0],fit.eval(a@x,m,True),m.min(),m.max(),flush=True)

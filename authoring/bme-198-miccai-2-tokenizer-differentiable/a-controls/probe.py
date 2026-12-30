import time,sys
from clinical_phantoms import *
from codec.svr import *
from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1,user_api='blas'):
    out=[]
    for s in build_all_scans(int(sys.argv[1])):
        start=time.monotonic()
        fit=Fit(s['x'].numpy().reshape(4,-1,8),s['questions'].numpy(),s['gates'].numpy())
        a,m=design(fit)
        r=fit.eval(a@fit.x,m,True)*1000
        print("cons",np.max(np.abs(expnorm(m[:24])@(a@fit.basis))),end=" ")
        print(s['name'],round(time.monotonic()-start,2),r.round(4),flush=True)
        out.append(r)
    print('mean',np.mean(out,0),'worst',np.max(out,0),'regime',np.mean(np.array(out).reshape(6,2,-1),1).max(0))

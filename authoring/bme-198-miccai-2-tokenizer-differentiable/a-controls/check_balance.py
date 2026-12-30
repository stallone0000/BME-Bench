from codec.svr import *
from clinical_phantoms import *
from threadpoolctl import threadpool_limits
import sys
with threadpool_limits(limits=1,user_api='blas'):
    for case in sys.argv[1:]:
        seed=int(case)
        s=build_scan(SCAN_SPECS[-1],seed)
        fit=Fit(s['x'].numpy().reshape(4,-1,8),s['questions'].numpy(),s['gates'].numpy())
        a,m=design(fit)
        target=np.array([.0115,.01355,.00736,.0114,.0029])
        def report(a,m,label):
            val=fit.eval(a@fit.x,m,True)
            print(seed,label,(val*1000).round(4),(100*(1-val/target)).round(2),flush=True)
        report(a,m,"base")
        for power in [16,32]:
            fit.power=power
            fit.w=(target/.005)**-2
            b,n=finish(fit,a,m)
            report(b,n,power)

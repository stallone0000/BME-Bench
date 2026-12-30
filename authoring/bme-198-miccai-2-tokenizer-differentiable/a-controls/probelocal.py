from codec.svr import *
from clinical_phantoms import *
from threadpoolctl import threadpool_limits
import sys
with threadpool_limits(limits=1,user_api='blas'):
    s=build_scan(SCAN_SPECS[-1],int(sys.argv[1]))
    fit=Fit(s['x'].numpy().reshape(4,-1,8),s['questions'].numpy(),s['gates'].numpy())
    target=np.array([.01150,.01355,.00736,.01140,.00290])
    def report(a,m,label):
        val=fit.eval(a@fit.x,m,True)
        print(label,(val*1000).round(4),(100*(1-val/target)).round(2),flush=True)
    a,m=design(fit)
    report(a,m,"base")
    b,n=polish(fit,a,m)
    report(b,n,"polish")

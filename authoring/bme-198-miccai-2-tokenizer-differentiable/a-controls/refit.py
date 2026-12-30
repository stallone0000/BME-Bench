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
    for power in [2,4,7]:
        fit.mult.fill(0)
        fit.power=power
        b,n=exchange(fit,a,m)
        fit.power=32
        b,n=finish(fit,b,n)
        report(b,n,power)
    fit=Fit(s['x'].numpy().reshape(4,-1,8),s['questions'].numpy(),s['gates'].numpy())
    fit.penalty=.35
    choices=[search(fit,i) for i in range(5,11)]
    fit.eps=0
    fit.w=(target/.005)**-2
    fit.power=2
    a,m=min(choices,key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
    b,n=exchange(fit,a,m)
    fit.power=32
    b,n=finish(fit,b,n)
    report(b,n,'restart')

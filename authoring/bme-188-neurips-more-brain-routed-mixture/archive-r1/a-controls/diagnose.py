import numpy as np
from phantoms import generate_subject, REGIMES, rel_l2
import adapter as m
from threadpoolctl import threadpool_limits
@threadpool_limits.wrap(limits=1,user_api="blas")
def check(seed,ri):
    p,_,truth=generate_subject(REGIMES[ri],seed+31*ri)
    order,data=m.sessions(p)
    a=m.Run(p,order,*data[0])
    loc=m.Localizer(p,order)
    w=truth['W'][order]
    b=a.linearize(loc.forward(0,w),False)
    a.register(b,np.zeros(a.m.count))
    state=a.state.copy()
    a=m.Run(p,order,*data[0])
    est=m.fit(loc,[a],[22,22,26,28,28])
    dev=est-w
    print(ri,seed,'err',round(rel_l2(est,w),5),'max',round(float(abs(dev).max()),3),'mix_error',sum(a.state!=state))
    for i in range(3):
        b=a.linearize(loc.forward(0,est),False)
        y=a.m.y-a.observe(b)
        scale=a.invstd
        diag=(a.m.q**2).sum(0)
        guess = np.zeros_like(y)
        for _ in range(16):
            z=guess+.55*(a.m.q.T@a.prec(y-a.m.q@guess))/diag[:,None]
            rms=np.sqrt(np.mean(((z/scale)[:,np.argsort(order)]).reshape(len(y),16,24)**2,axis=2))
            guess=z*np.repeat(np.maximum(0,1-.12/(rms+1e-9)),24,1)[:,order]
        prev=np.zeros_like(y,dtype=bool)
        prev[a.m.rows,a.m.cols]=True
        mask=np.repeat(rms>.45,24,1)
        print(' +',np.sum(mask[:,order]&~prev)//24,'-',np.sum(~mask[:,order]&prev)//24,'power',rms.max())
        a.m=m.Missing(p,a.raw,order,a.m.q,mask)
        est=m.fit(loc,[a],[22,22,26,28,28,34,35])
        print('  revised',rel_l2(est,w),'max',abs(est-w).max(),sum(a.state!=state))
        if not np.any(mask[:,order]!=prev):break
for base in [7392051,95082032,57143927]:
    for s in [base,base+7,base+362814-7392051]:
        check(s,1)
check(362814,3)

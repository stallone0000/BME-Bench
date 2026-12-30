from workloads import design
import numpy as np
src=open('fit.py').read()
exec(src[:src.index('    def objective')]+'''    return D,r''')
pairs=[transfer(dict(n=n,a0=a,b0=a+h),np.array(m)) for _,n,a,h,*m in design]
from scipy.optimize import minimize
def solve(pair,budget):
    D,r=pair
    def objective(u):
        f=[]
        g=[]
        for A,b,limit in zip(D,r,budget):
            y=A@u+b
            err=np.hypot(y,.015)
            f.append(err.mean()/limit)
            g.append((y/err)@A/(limit*len(y)))
        f=np.asarray(f)
        return f@f+np.sum(f**16), (2*f+16*f**15)@g
    u=minimize(objective,np.zeros(7),jac=True,method='BFGS',options={'maxiter':80}).x
    return [abs(A@u+b).mean() for A,b in zip(D,r)]
for budget in [[.55,.49,.51,.92,1.18,1.15]]+[[g,f,p,q,1.18,1.15] for g in [.52,.55] for f in [.47,.49] for p in [.36,.40,.44,.46] for q in [.85,.90,.94]]:
    v=np.array([solve(pair,budget) for pair in pairs])
    print(budget[:4],v.mean(0).round(4),v.max(0).round(4),flush=True)

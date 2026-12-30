from workloads import design
import numpy as np
src=open('fit.py').read()
exec(src[:src.index('    def objective')]+'''    return D,r,transform,basis,features,residual''')
pairs=[(np.array(m),transfer(dict(n=n,a0=a,b0=a+h),np.array(m))) for _,n,a,h,*m in design]
from scipy.optimize import minimize
def solve(pair,budget,weights):
    m,(D,r,transform,basis,features,residual)=pair
    def objective(u):
        f=[]
        g=[]
        for A,b,limit in zip(D,r,budget):
            y=A@u+b
            err=np.hypot(y,.015)
            f.append(err.mean()/limit)
            g.append((y/err)@A/(limit*len(y)))
        f=np.asarray(f)
        return weights@f+np.sum(f**16), (weights+16*f**15)@g
    u=np.zeros(7)
    for _ in range(2):
        u=minimize(objective,u,jac=True,method='BFGS',options={'maxiter':100}).x
        z=residual(features(len(r[2])//8,m*np.exp((transform@u)@basis)))
        r=[b-A@u for b,A in zip(z,D)]
    return [abs(b).mean() for b in z]
for w in [1.5,2,3]:
 for p in [4.5,5,5.5]:
  for q in [8,9]:
    budget=[.535,.47,.72,.935,1.18,1.18]
    v=np.array([solve(pair,budget,np.array([.5,.5,p,q,.5,1.6])*w) for pair in pairs])
    print(w,p,q,v.mean(0).round(4),v.max(0).round(4),flush=True)

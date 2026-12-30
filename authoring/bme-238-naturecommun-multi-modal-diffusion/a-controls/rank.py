import numpy as np
from fit import rows,fit
from scipy.optimize import nnls

def build(rna,atac,c,d,k):
    # Structured magnitude pruning. Each deletion triggers fresh constrained
    # regression at both endpoints. Ridge stabilizes overcomplete supports.
    n=rna.shape[1]
    graph=np.ones((n,n),bool)
    matrices=[]
    for z,b,m,v in rows(rna.numpy(),atac.numpy(),c,d):
        matrices.append(np.vstack((z*(b-m),.74*z*((b-m)**2-v),np.ones(n)*3,.025*np.eye(n))))
    rhs=np.zeros(len(matrices[0]))
    rhs[-n-1]=3.
    costs=np.zeros((2*n,n))
    def refresh(i):
        active=np.flatnonzero(graph[i] if i<n else graph[:,i-n])
        costs[i].fill(np.inf)
        if len(active)<=4: return
        a=matrices[i][:,active]
        w,r=nnls(a,rhs)
        costs[i,active]=w*w*(a[:-n-1]**2).sum(0)
    for i in range(2*n): refresh(i)
    for _ in range(n*(n-k)):
        cost=costs[:n]+costs[n:].T
        a,b=divmod(cost.argmin(),n)
        graph[a,b]=False
        refresh(a)
        refresh(n+b)
    return fit(rna,atac,c,d,graph)

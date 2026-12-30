import numpy as np
from fit import rows,fit
from scipy.optimize import nnls

def build(rna,atac,c,d,k):
    # Rowwise moment residuals become linear after clearing the partition
    # function. A deleted edge couples exactly two such residual problems.
    n=rna.shape[1]
    graph=np.ones((n,n),bool)
    matrices=[]
    for z,b,m,v in rows(rna.numpy(),atac.numpy(),c,d):
        matrices.append(np.vstack((z*(b-m),.74*z*((b-m)**2-v),np.ones(n))))
    rhs=np.zeros(len(matrices[0]))
    rhs[-1]=1.
    costs=np.zeros((2*n,n))
    def refresh(i):
        active=np.flatnonzero(graph[i] if i<n else graph[:,i-n])
        costs[i].fill(np.inf)
        if len(active)<=4: return
        a=matrices[i][:,active]
        w,r=nnls(a,rhs)
        costs[i,active]=0
        # Inactive variables have zero deletion cost. For positive ones,
        # re-solve with the column excluded to account for replacement.
        for j in np.flatnonzero(w):
            _,err=nnls(np.delete(a,j,axis=1),rhs)
            costs[i,active[j]]=max(0,err**2-r**2)
    for i in range(2*n): refresh(i)
    for _ in range(n*(n-k)):
        cost=costs[:n]+costs[n:].T
        a,b=divmod(cost.argmin(),n)
        graph[a,b]=False
        refresh(a)
        refresh(n+b)
    return fit(rna,atac,c,d,graph)

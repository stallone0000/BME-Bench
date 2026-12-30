"""Compare the fixed engine to an expanded dense cell-space GLS calculation."""
import numpy as np
import bridge

rng=np.random.default_rng(43609)
m,p,d=36,6,32
h=d*2
n=rng.integers(2,6,h)
a=rng.normal(size=(h,6))
k=a@a.T/45+np.eye(h)*.16
g=rng.binomial(2,.3,size=(m,p,d))
z=rng.normal(size=(m,h))
c=np.zeros((h,20))
c[:,:3]=rng.normal(size=(h,3))
c[:,3]=c[:,1]
s=np.repeat(np.eye(2),d,axis=0)
j=np.repeat(np.eye(h),n,axis=0)
v=np.eye(n.sum())+j@k@j.T
a=np.linalg.inv(v)
b=j@np.column_stack([s,c[:,:3]])
w=a-a@b@np.linalg.inv(b.T@a@b)@b.T@a
def worker(name,data,*extra):
    if name=='prepare':
        return z,c,k
    assert data['df']==h-5
    err=[]
    for i in range(m):
        x=np.kron(np.eye(2),g[i])@j.T
        y=j@z[i]
        err.append([np.max(abs(x@w@x.T-data['gram'][i])),
                    np.max(abs(x@w@y-data['cross'][i])),
                    abs(y@w@y-data['energy'][i])])
    print('max abs gram/cross/energy',np.max(err,axis=0))
    assert np.max(err)<1e-10
    return [np.zeros_like(g[:,:2,:p],dtype=float)]
bridge.worker=worker
bridge.evaluate(None,g,n,None)

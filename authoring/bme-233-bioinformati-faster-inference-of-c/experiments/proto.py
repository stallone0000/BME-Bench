import numpy as np
def top(a,r):
    return np.linalg.eigh(a)[1][:,-r:]

def prep(x,r):
    x=x/np.linalg.norm(x,axis=(1,2))[:,None,None]
    best=(np.linalg.svdvals(x)[:,:r]**2).sum(1)
    a=(x@x.transpose(0,2,1)).mean(0)
    b=(x.transpose(0,2,1)@x).mean(0)
    scale=best.mean()-sum(np.linalg.eigvalsh(m)[-r:].sum() for m in (a,b))/2
    return x,best,scale

def hooi(x,r,eta,steps=60):
    x,b,g=prep(x,r)
    y=x.transpose(0,2,1)
    right=top((y@x).mean(0),r)
    w=np.ones(5)/5
    best=np.inf
    for k in range(steps):
        z=x@right
        left=top(np.einsum('i,ijk->jk',w,z@z.transpose(0,2,1)),r)
        z=y@left
        right=top(np.einsum('i,ijk->jk',w,z@z.transpose(0,2,1)),r)
        loss=(b-((right.T@z)**2).sum((1,2)))/g
        if max(loss)<best:
            best=max(loss)
            result=loss.copy()
        w*=np.exp(eta*(loss-loss.mean())/(1+k/20))
        w/=w.sum()
    return result

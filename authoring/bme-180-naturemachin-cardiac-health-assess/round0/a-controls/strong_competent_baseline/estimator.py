"""Patient dictionary, masked lag search, sub-sample registration,
robust gain and quadratic baseline fitting, local ensemble."""
import numpy as np

def reconstruct(y,ids,lost,ref):
    b,c,n=y.shape
    bank=ref.reshape(-1,13,n)
    t=np.arange(n)
    valid=(~lost).repeat(25,-1).astype(float)
    shifts=np.arange(-11,12)
    idx=(t[None,:]-shifts[:,None]).clip(0,n-1)
    # Screen all 414 configurations after projecting out channel offsets.
    cost=np.zeros((b,18*len(shifts)))
    for k,id in enumerate(ids):
        w=valid[:,k]
        a=y[:,k]*w
        x=bank[:,id,idx].reshape(-1,n).copy()
        sw=w.sum(1,keepdims=True).clip(1)
        z=w@(x*x).T-2*a@x.T-((w@x.T-a.sum(1,keepdims=True))**2/sw)
        cost+=z
    lag=shifts[cost.reshape(b,18,-1).argmin(2)]
    # Keep all workloads of each conduction class. Resolve each lag continuously.
    lag=lag.reshape(-1).astype(float)
    index=np.tile(np.arange(18),b)
    rows=np.repeat(np.arange(b),18)
    # Subsample outside the depolarization interval.
    sub=np.r_[0:40:3,40:106,106:200:3]
    grid=(sub-100)/100
    h=np.array([np.ones_like(grid),grid,grid**2])
    data=y[rows][:,:,sub]
    mask=valid[rows][:,:,sub]
    wt=mask
    basis=bank[:,ids].copy()
    penalty=np.where(ids==12,1.4,.24)
    for it in range(5):
        u=(sub[None,:]-lag[:,None]).clip(0,n-1.0001)
        ix=u.astype(int)
        pick=(index[:,None,None],np.arange(c)[None,:,None],ix[:,None])
        x=basis[pick]
        dx=basis[index[:,None,None],np.arange(c)[None,:,None],ix[:,None]+1]-x
        x+=dx*(u-ix)[:,None]
        X=np.concatenate([x[:,:,None],np.broadcast_to(h,(len(rows),c,3,len(sub)))],axis=2)
        A=X*wt[:,:,None,:]
        gram=A@X.swapaxes(-1,-2)
        rhs=A@(data-x)[...,None]
        gram[:,:,0,0]+=penalty
        gram[:,:,1,1]+=.05
        gram[:,:,2,2]+=.10
        gram[:,:,3,3]+=.19
        fit=np.linalg.solve(gram,rhs)
        residual=data-x-(X.swapaxes(-1,-2)@fit)[...,0]
        wt=mask/np.sqrt(1+(residual/.065)**2)
        if it<4:
            grad=dx*(1+fit[:,:,0])
            lag-=np.clip((wt*residual*grad).sum((1,2))/((wt*grad**2).sum((1,2))+.001),-1,1)
    # Smooth nearby loads at the resolution of the residual noise.
    rho=2*.065**2*(np.sqrt(1+(residual/.065)**2)-1)
    score=((mask*rho).sum((1,2))+(fit[:,:,0,0]**2*penalty).sum(1)).reshape(b,18)
    p=np.exp(-(score-score.min(1,keepdims=True))/.014)
    p/=p.sum(1,keepdims=True)
    u=(t-lag[:,None]).clip(0,n-1.00001)
    ix=u.astype(int)
    def at(k):
        return bank[index[:,None,None],np.arange(12)[None,:,None],(ix+k)[:,None]]
    pred=at(0)*(1-(u-ix)[:,None])+at(1)*(u-ix)[:,None]
    return np.einsum('bi,bict->bct',p,pred.reshape(b,18,12,n))

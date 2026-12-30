import numpy as np
import torch as t

def rollout(net,b,u,grad):
    # The causal Jacobian is block triangular. Separate derivatives within
    # one encoder evaluation from derivatives through the rolling buffer.
    n,T,_=u.shape
    x=t.from_numpy(b['history'])
    cal=t.from_numpy(b['calendar'])
    act=t.from_numpy(b['condition'])
    mult=t.ones((n,T,8),dtype=x.dtype)
    mult[:,:,:3]=t.from_numpy(np.exp(u))
    def predict(h,d,z):
        def time(s):
            return dict(zip(('year','month','day','time'),d[:,s].unbind(2)))
        return net.inference_edit(t.full_like(h[:,0],t.nan),h.nan_to_num(),h.isnan(),
                    time(slice(6)),time(slice(6,7)),z,True)[0]
    for i in range(T):
        y=predict(x[:,i:],cal[:,i:i+7],act[:,i])*mult[:,i]
        x=t.cat((x,y[:,None]),dim=1)
    y=x[:,6:].numpy()
    if not grad: return y
    h=x[:,:-1].unfold(1,6,1).transpose(2,3).reshape(-1,6,8).requires_grad_()
    d=cal.unfold(1,7,1).transpose(2,3).reshape(-1,7,4)
    f=predict(h,d,act.flatten(0,1))*mult.flatten(0,1)
    local=t.stack([t.autograd.grad(j.sum(),h,retain_graph=True)[0]
                   for j in f.unbind(1)],dim=1).numpy().reshape(n,T,8,48)
    J=np.zeros((n,T+6,8,3*T))
    for i in range(T):
        J[:,i+6]=local[:,i]@J[:,i:i+6].reshape(n,48,-1)
        for j in range(3):
            J[:,i+6,j,3*i+j]=y[:,i,j]
    c=b['channel']
    row=np.arange(n)[:,None]
    w=b['mix']
    obs=(w@y)[row,np.arange(c.shape[1]),c]
    jac=np.einsum('nmt,nmtd->nmd',w,J[:,6:].transpose(0,2,1,3)[row,c])
    return np.log(obs), jac/obs[:,:,None]

def modes(H,g):
    # Integrate each suffix as a continuous random effect for branch scoring.
    k=len(g)
    order=np.arange(k)
    H=H[order][:,order]
    g=g[order]
    R=np.linalg.cholesky(H+np.eye(k)).T
    q=np.linalg.solve(R.T,g)
    x=np.zeros((1,k))
    cost=np.zeros(1)
    for j in range(k-1,-1,-1):
        e=x@R[j]-q[j]
        c=np.r_[cost+(e-R[j,j])**2,cost+(e+R[j,j])**2]
        ids=np.argsort(c)[:96]
        x=x[ids%len(x)]
        x[:,j]=np.where(ids>=len(e),1.,-1.)
        cost=c[ids]
    w=np.exp(-.5*(cost-cost.min()))
    return (w@x/w.sum())[np.argsort(order)]

def recover(net,b):
    n,T,_=b['keep'].shape
    u=np.zeros((n,T,3))
    L=b['factor']
    B=b['bias']/b['sigma'][:,:,None]
    for iteration in range(4):
        pred,J=rollout(net,b,u,True)
        r=(b['log_reading']-pred+np.einsum('nmd,nd->nm',J,u.reshape(n,-1)))/b['sigma']
        A=(J@L)/b['sigma'][:,:,None]
        AT=A.transpose(0,2,1)
        F=np.linalg.solve(AT@A+np.eye(3*T),AT)
        D=B.transpose(0,2,1)
        W=D-(D@A)@F
        H=W@B
        g=np.einsum('nkm,nm->nk',W,r)
        if iteration in (0,2): s=np.stack([modes(h,v) for h,v in zip(H,g)])
        u=((L@F)@(r[:,:,None]-B@s[:,:,None])).reshape(n,T,3)
    u=u.clip(-.55,.55)
    return u,s

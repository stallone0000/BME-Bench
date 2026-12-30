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
    return y,J[:,6:]


def instrument(b,y,jac):
    # Rows of each pair use separate chambers. Mix the two outlets only
    # after updating the active channel of each chamber.
    n,T,_=y.shape
    m=b['channel'].shape[1]
    d=3*T
    i=np.arange(n)
    c=b['channel']
    a=np.zeros((n,8,1+d))
    a[:,:,0]=1.
    v=np.concatenate((y[...,None],jac),axis=3)
    local=np.empty((n,m,1+d))
    for j in range(m):
        key=i,c[:,j]
        x=np.einsum('nt,ntd->nd',b['mix'][:,j],v[i,:,c[:,j]])
        a[key]=x+(a[key]-x)*b['retain'][:,j,None]
        local[:,j]=a[key]
    x=b['exchange'][...,None]
    direct=local*(1-x)
    other=local[i^1]*x
    level=direct[:,:,0]+other[:,:,0]
    J=np.empty((n,m,2*d))
    J[::2]=np.concatenate((direct[::2,:,1:],other[::2,:,1:]),axis=-1)
    J[1::2]=np.concatenate((other[1::2,:,1:],direct[1::2,:,1:]),axis=-1)
    return np.log(level),J/level[...,None]


# A balanced quartet has six configurations, forming three antipodal pairs.
BASIS=np.array([[1.,1,-1,-1],[1.,-1,1,-1],[1.,-1,-1,1]])
BOOK=np.vstack([BASIS,-BASIS])

def decode(H,g):
    # Search in order of decreasing information, integrating unassigned
    # bridge states as random effects in the triangular partial distances.
    n,k=g.shape
    groups=k//4
    # Remove each common-mode direction, which has zero prior variance.
    C=np.kron(np.eye(groups),BASIS.T/2)
    H=C.T@H@C
    g=(C.T@g[...,None])[...,0]
    code=BOOK@BASIS.T/2
    k=groups*3
    power=np.diagonal(H,axis1=1,axis2=2).reshape(n,groups,3).sum(2)
    order=(3*power.argsort(axis=1)[:,:,None]+np.arange(3)).reshape(n,k)
    batch=np.arange(n)[:,None]
    P=H[batch[:,:,None],order[:,:,None],order[:,None,:]]
    R=np.linalg.cholesky(P+.75*np.eye(k))
    z=np.linalg.solve(R,g[batch,order,None])[:,:,0]
    paths=np.zeros((n,1,k))
    costs=np.zeros((n,1))
    for j in range(k-3,-1,-3):
        residual=paths[:,:,j+3:]@R[:,j+3:,j:j+3]-z[:,None,j:j+3]
        basis=code@R[:,j:j+3,j:j+3]
        trial=(costs+(residual**2).sum(2))[:,:,None]+(basis**2).sum(2)[:,None]+2*residual@basis.transpose(0,2,1)
        trial=trial.reshape(n,-1)
        count=min(trial.shape[1],72)
        take=np.argpartition(trial,count-1,axis=1)[:,:count]
        costs=trial[batch,take]
        paths=paths[batch,take//6]
        paths[:,:,j:j+3]=code[take%6]
    w=np.exp(-.5*(costs-costs.min(1,keepdims=True)))
    s=np.einsum('np,npk->nk',w,paths)/w.sum(1,keepdims=True)
    return s[batch,order.argsort(axis=1)]@C.T


def system(b,u,s,y,jac):
    n,T,_=u.shape
    p=n//2
    l,J=instrument(b,y,jac)
    B=b['bias']+l[...,None]*b['slope']
    gain=1+(b['slope']@s.repeat(2,0)[...,None])
    J=(J*gain).reshape(p,-1,6*T)
    r=(b['log_reading']-l).reshape(p,-1,1)+J@u.reshape(p,-1,1)
    sigma=b['sigma'].reshape(p,-1,1)
    F=np.zeros((p,6*T,6*T))
    F[:,:3*T,:3*T]=b['factor'][::2]
    F[:,3*T:,3*T:]=b['factor'][1::2]
    A=(J@F)/sigma
    B=B.reshape(p,-1,s.shape[1])/sigma
    r=r/sigma
    At=A.transpose(0,2,1)
    W=np.linalg.solve(At@A+np.eye(6*T),At)
    Bt=B.transpose(0,2,1)
    Q=Bt-(Bt@A)@W
    return Q@B,(Q@r)[:,:,0],F@W,r,B


def recover(net,b):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        return estimate(net,b)


def estimate(net,b):
    n,T,_=b['keep'].shape
    u=np.zeros((n,T,3))
    s=np.zeros((n//2,b['bias'].shape[-1]))
    for step in range(3):
        y,jac=rollout(net,b,u,True)
        H,g,G,r,B=system(b,u,s,y,jac)
        if step<2:
            s=decode(H,g)
        u=(G@(r-B@s[...,None])).reshape(n,T,3).clip(-.55,.55)
    return u,s.repeat(2,0).clip(-1,1)

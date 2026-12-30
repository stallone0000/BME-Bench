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


def instrument(b,y,jac,route,shared=None):
    # Streams arrive at the valve in patient order. Downstream states are
    # tied to physical lanes and need sensitivities to *both* patients.
    n,T,_=y.shape
    m=b['channel'].shape[1]
    d=3*T
    i=np.arange(n)
    chamber=np.zeros((n,8,1+2*d))
    chamber[:,:,0]=1.
    surface=.225*chamber
    v=np.zeros((n,T,8,1+2*d))
    v[:,:,:,0]=y
    v[::2,:,:,1:d+1]=jac[::2]
    v[1::2,:,:,d+1:]=jac[1::2]
    out=np.empty((n,m,1+2*d))
    # Consecutive candidate routes share a prefix. Reuse the physical
    # states and derivatives at the last valve boundary they share.
    start=0
    if shared is not None and shared:
        old,states,previous=shared
        start=int(np.flatnonzero((old!=route).any(0))[0])*5
        if start:
            chamber,surface=(z.copy() for z in states[start])
            out[:,:start]=previous[:,:start]
    elif shared is not None:
        states={}
    for j in range(start,m):
        if shared is not None and j and j%5==0:
            states[j]=(chamber.copy(),surface.copy())
        c=b['channel'][:,j]
        key=i,c
        raw=np.einsum('nt,ntd->nd',b['mix'][:,j],v[i,:,c])
        x=raw[i^route[:,j//5].repeat(2)]
        x+=b['retain'][:,j,None]*(chamber[key]-x)
        w=surface[key]
        a=b['uptake'][:,j]
        r=b['elute'][:,j]
        z=1/(1+x[:,0])
        free=a*(1-w[:,0]/.45)
        dw=(free*z*z)[:,None]*x-(r+a*(1-z)/.45)[:,None]*w
        dw[:,0]=free*(1-z)-r*w[:,0]
        surface[key]=w+dw
        chamber[key]=x-dw
        out[:,j]=x-dw
    if shared is not None:
        shared[:]=[route,states,out.copy()]
    out+=b['exchange'][...,None]*(out[i^1]-out)
    return np.log(out[:,:,0]),out[:,:,1:]/out[:,:,:1]


# A balanced quartet has six configurations, forming three antipodal pairs.
BASIS=np.array([[1.,1,-1,-1],[1.,-1,1,-1],[1.,-1,-1,1]])
BOOK=np.vstack([BASIS,-BASIS])

def decode(H,g,width=80):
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
        count=min(trial.shape[1],width)
        take=np.argpartition(trial,count-1,axis=1)[:,:count]
        costs=trial[batch,take]
        paths=paths[batch,take//6]
        paths[:,:,j:j+3]=code[take%6]
    w=np.exp(-.5*(costs-costs.min(1,keepdims=True)))
    s=np.einsum('np,npk->nk',w,paths)/w.sum(1,keepdims=True)
    # Undo the completed square and common 0.75 prior contribution
    # when comparing different valve paths.
    energy=costs.min(1)-(z*z).sum(1)-3*groups-2*np.log(w.sum(1))
    return s[batch,order.argsort(axis=1)]@C.T,energy


def system(b,u,s,y,jac,route):
    n,T,_=u.shape
    p=n//2
    l,J=instrument(b,y,jac,route)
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


def rank_routes(b,u,s,y,jac,prior):
    # Condition the edit prior on earlier assays at the current linearization.
    # Integrate residual uncertainty of old trims as a Gaussian nuisance.
    n,T,_=u.shape
    p=n//2
    h=T-prior.shape[1]
    m=min(b['mix'].shape[1],h*5)
    k=min(s.shape[1],48)
    F=np.zeros((p,6*T,6*T))
    F[:,:3*T,:3*T]=b['factor'][::2]
    F[:,3*T:,3*T:]=b['factor'][1::2]
    paths=np.indices([2]*h).reshape(h,-1).T
    sigma=b['sigma'][:,-m:].reshape(p,2*m,1)
    shared=[]
    def design(bits):
        route=np.concatenate((prior,np.broadcast_to(bits,(p,h))),axis=1)
        return instrument(b,y,jac,route,shared)
    level,J=design(paths[0])
    if T>h:
        oldJ=J[:,:-m]*(1+b['slope'][:,:-m]@s.repeat(2,0)[...,None])
        A=(oldJ.reshape(p,-1,6*T)@F)/b['sigma'][:,:-m].reshape(p,-1,1)
        F=F@np.linalg.cholesky(np.linalg.inv(np.eye(6*T)+A.transpose(0,2,1)@A))
    estimates=[]
    C=np.kron(np.eye(k//4),BASIS.T/np.sqrt(3))
    for j,bits in enumerate(paths):
        if j:
            level,J=design(bits)
        level=level[:,-m:]
        response=(b['log_reading'][:,-m:]-level).reshape(p,2*m,1)/sigma
        D=(b['bias'][:,-m:]+level[...,None]*b['slope'][:,-m:]).reshape(p,2*m,-1)/sigma
        A=(J[:,-m:].reshape(p,2*m,-1)@F)/sigma
        V=A@A.transpose(0,2,1)+np.eye(2*m)
        if T>h:
            old=D[:,:,:-k]
            response-=old@s[:,:-k,None]
            V+=(old*(1-s[:,None,:-k]**2))@old.transpose(0,2,1)
        D=D[:,:,-k:]
        B=D@C
        W=V+B@B.transpose(0,2,1)
        cost=np.linalg.slogdet(W)[1]+(response.transpose(0,2,1)@np.linalg.solve(W,response))[:,0,0]
        estimates.append((cost,V,response,D))
    relaxed,V,r,D=(np.stack(arr,axis=1) for arr in zip(*estimates))
    # Marginal likelihood of the leading routes under discrete bridges.
    ix=relaxed.argsort(axis=1)[:,:10]
    row=np.arange(p)[:,None]
    def take(arr):
        return arr[row,ix].reshape(-1,*arr.shape[2:])
    V,r,D=map(take,(V,r,D))
    Q=D.transpose(0,2,1)@np.linalg.inv(V)
    _,energy=decode(Q@D,(Q@r)[:,:,0],width=64)
    cost=energy+np.linalg.slogdet(V)[1]+(r.transpose(0,2,1)@np.linalg.solve(V,r))[:,0,0]
    choice=ix[np.arange(p),cost.reshape(p,-1).argmin(axis=1)]
    return np.concatenate((prior,paths[choice]),axis=1)


def estimate(net,b):
    n,T,_=b['keep'].shape
    u=np.zeros((n,T,3))
    s=np.zeros((n//2,b['bias'].shape[-1]))
    prior=np.empty((n//2,0),dtype=np.int64)
    if T>4:
        prior,old_u,old_s=net._filter
        s[:,:-48]=old_s
        u[:,:-4]=old_u
        # Conditional prior mean of the four new visits.
        f=b['factor']
        z=np.linalg.solve(f[:,:-12,:-12],old_u.reshape(n,-1,1))
        u[:,-4:]=(f[:,-12:,:-12]@z).reshape(n,4,3)
    for step in range(3):
        y,jac=rollout(net,b,u,True)
        if step==0:
            route=rank_routes(b,u,s,y,jac,prior)
        H,g,G,r,B=system(b,u,s,y,jac,route)
        if step<2:
            s,_=decode(H,g)
            s=s.clip(-1,1)
        u=(G@(r-B@s[...,None])).reshape(n,T,3).clip(-.55,.55)
    net._filter=(route,u.copy(),s) if n>8 and T<12 else None
    return u,s.repeat(2,0)

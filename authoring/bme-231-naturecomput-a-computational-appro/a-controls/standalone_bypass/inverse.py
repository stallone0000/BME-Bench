
def _local(state, theta, drive):
    """Simultaneous 2.5 ms update. Each argument may contain broadcast arrays."""
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * .001, i * .001
    external = numpy.maximum(0., drive + tonic) * .001
    dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
    dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
    dW = -W_e / 500. + b_e * E
    return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW



import numpy as np


def _tick(state, pools, pars, u, use, refill, regions=None):
    x,y,c,b,t = pools
    effective = pars[0], pars[1]+1.15*(b+t), pars[2], pars[3]
    capture = c*(1-b-t)*(1-np.exp(-.009*state[1]))
    delta = capture-.016*b
    if regions is None:
        c = c-delta.mean(axis=1,keepdims=True)
    else:
        # Follow the unperturbed bath in the simultaneous sensitivity runs.
        c = c-np.repeat(delta.reshape(-1,c.size//regions,regions)[0].mean(1),regions)
    b,t = .991*b+delta,t+.009*b
    e = state[0]
    released = x*(1-np.exp(-.0025*use*e))
    nxt = x-released+(1-x-y)*refill, np.exp(-2.5/12)*y+released,c,b,t
    return _local(state,effective,u-.12*e*(1-x)),nxt


def _condition(d, pars, record):
    # Leading dimension indexes simultaneous parameter perturbations.
    v = d['drive'].reshape(-1,*d['drive'].shape[-2:])
    initial = d['initial'].reshape(-1,v.shape[1],3)
    use = d['use'].ravel()
    refill = 1-np.exp(-2.5/d['recovery'].ravel())
    n = d["use"].shape[1]
    pools = (1.,0.,np.zeros(use.shape),0.,0.)
    logs = []
    for j in range(v.shape[1]):
        x,y,c,b,t = pools
        pools = x,y,c+np.repeat(d['dose'][:,j],n),b,t
        e,i,w = initial[:,j].T
        if j:
            w = .18*w+.82*state[2]
        state = (e,i,w)
        for k,u in enumerate(v[:,j].T):
            state,pools = _tick(state,pools,pars,u,use,refill,n)
            if record and k%2:
                logs.append(np.stack(state[:2],-1))
    if record:
        return np.log1p(np.stack(logs,2))
    return state[2],pools


from itertools import permutations
_PERM = np.array(list(permutations(range(4))))


def _register(atlas, observed, retry=False):
    # Alternate exact quartet assignments and robust regression. With a
    # balanced reference, bundle means can be uninformative. Use a bank
    # of deterministic starts and compare the refits in observation space.
    b,n,k = atlas.shape
    A = atlas.reshape(b,-1,4,k)
    Z = observed.reshape(b,-1,4,5)
    U = A.sum(2)
    eye = np.eye(k)
    rng = np.random.default_rng(9147 + int(retry))
    starts = 192 if retry else 56
    coef = np.broadcast_to(rng.standard_normal((starts,k,5)),(b,starts,k,5)).copy()
    coef[:,0] = np.linalg.solve(U.transpose(0,2,1)@U+.45*eye,
                                U.transpose(0,2,1)@Z.sum(2))
    target = observed[:,None]
    for step in range(24):
        pred = (atlas[:,None] @ coef).reshape(b,-1,n//4,4,5)
        sim = Z[:,None] @ pred.swapaxes(-1,-2)
        score = sum(sim[...,j,_PERM[:,j]] for j in range(4))
        idx = _PERM[score.argmax(axis=-1)]
        row = (idx+np.arange(0,n,4)[None,None,:,None]).reshape(b,-1,n)
        F = atlas[np.arange(b)[:,None,None],row]
        err = np.sum((F@coef-target)**2,-1)
        Ft = (F/(max(1.,8.-step)+err[...,None])).swapaxes(-1,-2)
        coef = np.linalg.solve(Ft@F+.025*eye,Ft@target)
    cost = np.log1p(np.sum((F@coef-target)**2,-1)).sum(-1)
    sel = np.arange(b),cost.argmin(1)
    result = idx[sel],F[sel],coef[sel]
    if not retry:
        weak = np.nonzero(cost[sel] > .22*n)[0]
        if weak.size:
            alt = _register(atlas[weak],observed[weak],True)
            err = np.log1p(np.sum((alt[1]@alt[2]-observed[weak])**2,-1)).sum(-1)
            better = err < cost[sel][weak]
            for old,new in zip(result,alt):
                old[weak[better]] = new[better]
    return result


def _fit(d):
    b,n,r,m,_ = d['obs'].shape
    p = b*n//2
    h = r*m*2
    inv = np.linalg.inv(d['color'])
    readout = (inv@d['sensor']).reshape(p,2,r,2,2)
    obs = (d['obs']@inv.swapaxes(-2,-1)).reshape(p,-1)
    good = np.isfinite(obs)
    target = np.nan_to_num(obs)
    leak = d['leak'].reshape(p,2,r*m,1)
    base = np.repeat(d['mean'],n,axis=0)
    scale = np.repeat(d['spread'],n,axis=0)
    bumps = np.vstack([np.zeros(4),np.eye(4)])[:,None,:]*1e-5
    # One pair block has ten source variables and four nuisance
    # coefficients per epoch on each of its two detector heads.
    drift = np.repeat(d['drift'],n//2)
    trend = np.stack([1.6*np.ones(m),.95*np.linspace(-1,1,m)],1)
    nuisance = np.einsum('ij,kl,tu->itljku',np.eye(2*r),np.eye(2),trend).reshape(2*h,-1)
    dim = 10+8*r
    J = np.empty((p,2*h,dim))
    J[:,:,10:] = nuisance*drift[:,None,None]
    def compute(x):
        z = x[:,:10].reshape(-1,5)
        pars = base+scale*np.tanh(.7*(z[None,:,:4]+bumps))
        logs = _condition(d,np.moveaxis(pars,-1,0),True)
        a = np.tanh(.7*z[:,4])
        gain = (1+.20*a)[:,None,None]
        signal = (logs[0]*gain).reshape(p,2,r*m,2)
        deriv = np.empty((5,2*p,r*m,2))
        deriv[:4] = (logs[1:]-logs[:1])*1e5*gain
        deriv[4] = logs[0]*(.14*(1-a*a))[:,None,None]
        deriv = deriv.transpose(1,2,3,0).reshape(p,2,r*m,2,5)
        raw = signal*(1-leak)+signal[:,::-1]*leak
        pred = (raw.reshape(p,2,r,m,2)@readout.swapaxes(-1,-2)).reshape(p,2*h)
        for j in range(2):
            local = deriv[:,j,None]*np.where(np.arange(2)[None,:,None,None]==j,
                                             1-leak,leak)[...,None]
            J[:,:,5*j:5*j+5] = (readout[:,:,:,None]@local.reshape(p,2,r,m,2,5)).reshape(p,-1,5)
        return pred+(x[:,10:]@nuisance.T)*drift[:,None]-target

    q = float(d['nugget'])
    atlas = d["basis"]*np.sqrt(1-q*q)
    x = np.zeros((p,dim))
    for it in range(24):
        if it == 11:
            order,aligned,coef = _register(atlas,x[:,:10].reshape(b,n,5))
            F = np.einsum('bnk,ij->bnikj',aligned,np.eye(5)).reshape(b,5*n,-1)
            Ft = F.swapaxes(1,2)
        e = compute(x)
        c = max(2.7,25.*.58**(it%11) if it<16 else 0.)
        w = good/(1+(e/c)**2)
        trans = J.swapaxes(1,2)*w[:,None,:]
        H = trans@J + np.eye(dim)
        g = (trans@e[...,None])[...,0]+x
        # Start with a relaxed regional prior then restore the full
        # atlas covariance. Eliminate all pair blocks before the atlas.
        if it < 11:
            H += np.eye(dim)*(max(.001,.06*.35**it)*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
            step = -np.linalg.solve(H,g[...,None])[...,0]
            x += step/np.maximum(1.,np.max(np.abs(step[:,:10]),1,keepdims=True)/1.25)
            continue
        strength = 1.
        precision = strength/(q*q)
        H[:,:10,:10] += (precision-1)*np.eye(10)
        g[:,:10] += (precision-1)*x[:,:10]
        damp = max(.0002,.07*.35**it)
        H += np.eye(dim)*(damp*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
        D = np.linalg.inv(H)
        step = -(D@g[...,None])[...,0]
        raw = (x[:,:10]+step[:,:10]).reshape(b,-1,1)
        DL = D[:,:,:10]@F.reshape(p,10,-1)
        small = strength*np.eye(F.shape[2])+precision*(Ft@(F-precision*DL[:,:10].reshape(F.shape)))
        coef = np.linalg.solve(small,precision*(Ft@raw))
        step += precision*(DL.reshape(b,-1,F.shape[2])@coef).reshape(p,dim)
        x += step/np.maximum(1.,np.max(np.abs(step[:,:10]),1,keepdims=True)/1.35)
    z = x[:,:10].reshape(b,-1,4,5)
    mapped = np.take_along_axis(z,order.argsort(axis=-1)[...,None],axis=2)
    return (base+scale*np.tanh(.7*mapped.reshape(-1,5)[:,:4])).reshape(b,n,4)


def identify(batch):
    return np.concatenate([_fit({k:v[j:j+16] if v.ndim else v for k,v in batch.items()})
                           for j in range(0,len(batch['mean']),16)])

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

K, L = 24, 42
R = np.vstack([np.eye(K).reshape(K//s, s, K).mean(1) for s in (1,2,4)])
blocks = [slice(0,24),slice(24,36),slice(36,42)]


def expnorm(z):
    a = np.exp(z-z.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def hold(raw, eps):
    x = raw.copy()
    peak = lag = bound = np.zeros(x.shape[1])
    x[0,:,6] = 0.
    tape = []
    for t,r,k in [(1,.55,3.),(2,.4,5.),(3,.15,9.)]:
        delta = raw[t,:,3] - raw[0,:,3]
        d = delta - peak
        if eps:
            a = np.sqrt(d*d + eps**2)
            slope = .5*(1+d/a)
            peak = peak + .5*(d+a)
        else:
            slope = d>0
            peak = peak + d.clip(0)
        lag = lag*r + (1-r)*delta.clip(0)
        inv = 1/(1+k*lag)
        tape.append((slope,r,delta>0,inv,k*(1-bound)*inv*inv))
        bound = (bound+k*lag)*inv
        x[t,:,3] += 1.4*peak + .4*bound
        x[t,:,6] = bound
    return x, tape


def features(nodes):
    pos = nodes[:,:3]
    att = nodes[:,3::8]
    dip = pos[:,None,:]*(att[:,1:]-att[:,:1])[:,:,None]
    return np.column_stack((pos,att,dip.reshape(-1,9)))


def pull(nodes, v):
    # Vector-Jacobian product for the moment map of a fine node.
    g = np.zeros_like(nodes)
    att = nodes[:,3::8]
    tensor = v[7:].reshape(3,3)
    g[:,:3] = v[:3]+(att[:,1:]-att[:,:1])@tensor
    g[:,3::8] = v[3:7]
    h = nodes[:,:3]@tensor.T
    g[:,11::8] += h
    g[:,3] -= h.sum(1)
    return g


def moments(q, x, prob):
    keys = x[..., :4]
    u = (x[..., None]*keys[:, :, None, :]).reshape(4,-1,32)
    c = np.exp(q @ keys.swapaxes(1,2))*prob
    z = c.sum(-1,keepdims=True)
    p = c/z
    y = p @ x
    d = (p @ u).reshape(4,-1,8,4) - y[...,None]*y[:,:,None,:4]
    return np.log(z),y,d,p,u


class Fit:
    def __init__(self, raw, q, gates):
        self.x = raw.transpose(1,0,2).copy().reshape(-1,32)
        self.q = q
        self.g = np.repeat(gates,[24,12,6],axis=1)
        self.ref = moments(q,hold(raw,0)[0],1/len(self.x))
        self.w = 1/np.square([1.1,1.35,.9,1.1,.65])
        self.eps = 0.
        feat = features(self.x)
        self.center = feat.mean(0)
        _, sv, vt = np.linalg.svd(feat-self.center,full_matrices=False)
        self.transform = vt.T * (np.sqrt(len(feat))/sv.clip(1.e-7))
        self.mult = np.zeros(16)
        self.penalty = 0.
        self.power = 1

    def eval(self, nodes, logits, report=False):
        m = np.concatenate([expnorm(logits[b]) for b in blocks])
        raw = (R @ nodes).reshape(L,4,8).transpose(1,0,2)
        x, tape = hold(raw,self.eps)
        z,y,d,p,u = moments(self.q,x,self.g*m)
        dz, dy, dd = z-self.ref[0], y-self.ref[1], d-self.ref[2]
        diff = dy[1:,:,[3,6,7]] - dy[:1,:,[3,6,7]]
        if report:
            return np.array([(v*v).mean()**.5 for v in
                             (dz,dy[:,:,:3],dy[:,:,3:],dd,diff)])
        weights = self.w
        if self.power > 1:
            # Gradient of the p-norm of scaled mean squared errors. Euler's
            # identity makes the weighted sum below the same scalar loss.
            mse = np.array([(v*v).mean() for v in
                            (dz,dy[:,:,:3],dy[:,:,3:],dd,diff)])
            scaled = weights*mse
            scale = np.mean(scaled**self.power)**(1/self.power)
            weights = weights*(scaled/max(1.e-20,scale))**(self.power-1)
        wz,wl,wh,wj,wt = weights
        dr = dy*np.array([wl/3]*3+[wh/5]*5)
        dc = dd*(wj/32)
        dt = diff*(wt*4/9)
        loss = (wz*(dz*dz).sum()+(dy*dr).sum()+(dd*dc).sum()+(diff*dt).sum())
        dr[1:,:,[3,6,7]] += dt
        dr[0,:,[3,6,7]] -= dt.sum(0).T
        dr -= (dc*y[:,:,None,:4]).sum(-1)
        dr[:,:,:4] -= (dc*y[...,None]).sum(2)
        dc = dc.reshape(4,-1,32)
        b = dr @ x.swapaxes(1,2) + dc @ u.swapaxes(1,2)
        b = p*(b - (b*p).sum(2,keepdims=True)+wz*dz)
        du = (p.swapaxes(1,2) @ dc).reshape(4,L,8,4)
        dx = p.swapaxes(1,2)@dr + (du*x[:,:,None,:4]).sum(3)
        dx[:,:,:4] += b.swapaxes(1,2)@self.q + (du*x[...,None]).sum(2)
        dm = b.sum((0,1))
        for r in blocks:
            dm[r] -= m[r]*dm[r].sum()
        peak = lag = bound = 0.
        for t in (3,2,1):
            slope,r,positive,inv,rate = tape[t-1]
            peak = peak + 1.4*dx[t,:,3]
            bound = bound + .4*dx[t,:,3] + dx[t,:,6]
            lag = lag + rate*bound
            d = slope*peak + (1-r)*positive*lag
            dx[t,:,3] += d
            dx[0,:,3] -= d
            peak = peak*(1.-slope)
            bound = bound*inv
            lag = lag*r
        dx[:,:,6] = 0.
        dn = R.T @ dx.transpose(1,0,2).reshape(L,32)
        if self.penalty:
            h = (features(nodes)-self.center)@self.transform
            residual = m[:K]@h
            lam = self.mult + self.penalty*residual
            loss += residual@(self.mult + lam)
            dn += m[:K,None]*pull(nodes,self.transform@lam)
            dm[:K] += m[:K]*((h - m[:K]@h)@lam)
        return .5*loss, dn, dm


def clusters(fit, seed):
    rng = np.random.default_rng(seed)
    x = fit.x
    v = x.reshape(-1,4,8).mean(1)
    v[:,4:] *= .55
    dens = fit.ref[3].mean((0,1))**.7
    d = np.ones(len(x))
    centers = []
    for i in range(K):
        h = dens*d
        center = v[rng.choice(len(v),p=h/h.sum())]
        centers.append(center)
        d = np.minimum(cdist(v,[center],'sqeuclidean')[:,0],d if i else np.inf)
    centers = np.array(centers)
    for _ in range(20):
        dist = cdist(centers,v,'sqeuclidean')
        group = dist.argmin(0)
        a = np.eye(K)[group].T*dens
        centers = (a @ v)/a.sum(1,keepdims=True)
    # Co-locate neighbouring cells within consecutive dyadic blocks.
    order = np.arange(K)[:,None]
    for _ in range(2):
        h = centers[order].mean(1)
        d = cdist(h,h)
        np.fill_diagonal(d,np.inf)
        pairs = []
        for k in range(len(h)//2):
            i,j = np.unravel_index(d.argmin(), d.shape)
            pairs.extend((i,j))
            d[[i,j],:] = np.inf
            d[:,[i,j]] = np.inf
        order = order[pairs].reshape(len(h)//2,-1)
    order = order.ravel()
    dist = dist[order]
    freq = np.bincount(group,minlength=K)[order]
    logits = np.log(R @ freq)
    return dist, logits


def refine(fit, a, mass, idx, steps, mask=None):
    support = fit.x[idx]
    start = np.sqrt(np.take_along_axis(a,idx,axis=1))
    start[start < .0001] = .033

    if mask is not None:
        start *= mask

    def fun(z):
        amp = z[:-L].reshape(K,-1)
        norm = (amp*amp).sum(1,keepdims=True)
        w = amp*amp/norm
        y = np.einsum('ij,ijk->ik',w,support)
        f,dy,dm = fit.eval(y,z[-L:]*2)
        dw = np.einsum('ik,ijk->ij',dy,support)-(dy*y).sum(1,keepdims=True)
        return f,np.concatenate([(2*amp*dw/norm).ravel(),dm*2])

    res = minimize(fun,np.r_[start.ravel(),mass*.5],jac=True,method='L-BFGS-B',
                   options=dict(maxiter=steps,maxcor=16,ftol=1e-14,gtol=1e-10))
    a = np.zeros_like(a)
    amp2 = res.x[:-L].reshape(K,-1)**2
    np.put_along_axis(a,idx,amp2/amp2.sum(1,keepdims=True),axis=1)
    mass = res.x[-L:]*2
    for b in blocks:
        mass[b] -= (mass[b].max()+mass[b].min())/2
    return a,mass.clip(-20,20)


def search(fit, seed):
    dist,m = clusters(fit,seed)
    a = expnorm(-dist/(np.sort(dist,axis=1)[:,20:21]+1.e-8))
    fit.eps = .008
    for count in [24,16,10,8,6,5,4,3]:
        _,dy,_ = fit.eval(a@fit.x,m)
        cost = dy@fit.x.T
        active = np.argsort(-a,axis=1)[:,:count]
        np.put_along_axis(cost,active,np.inf,axis=1)
        idx = np.column_stack([active,np.argsort(cost,axis=1)[:,:6]])
        a,m = refine(fit,a,m,idx,90)
        fit.eps *= .7
    fit.eps = .00025
    for n in (5,4,3,2):
        a,m = refine(fit,a,m,np.argsort(-a,axis=1)[:,:n],145)
    return a,m


def conserve(fit,a,m,idx):
    # Finish on the constraint manifold with minimum-norm steps in
    # amplitudes and fine mass logits. No new support can be introduced.
    v = fit.x[idx]
    p = np.sqrt(np.take_along_axis(a,idx,axis=1))
    for _ in range(60):
        w = expnorm(m[:K])
        nodes = np.einsum('ij,ijk->ik',p*p,v)
        h = (features(nodes)-fit.center)@fit.transform
        r = w@h
        if np.linalg.norm(r) < 1.e-11:
            break
        dv = v-nodes[:,None]
        att = nodes[:,3::8]
        d = dv[:,:,3::8]
        cross = (dv[:,:,None,:3]*(att[:,None,1:]-att[:,None,:1])[...,None]
                 +nodes[:,None,None,:3]*(d[:,:,1:]-d[:,:,:1])[...,None])
        deriv = np.concatenate((dv[:,:,:3], d, cross.reshape(K,2,9)),axis=2)
        da = (2*w[:,None]*p)[...,None]*(deriv@fit.transform)
        dm = w[:,None]*(h-r)
        j = np.vstack((da.reshape(-1,16),dm))
        update = np.linalg.lstsq(j.T,r,rcond=1.e-10)[0]
        damp = min(1.,.15/max(abs(update).max(),1.e-15))
        p -= damp*update[:-K].reshape(p.shape)
        p /= np.linalg.norm(p,axis=1,keepdims=True)
        m[:K] -= damp*update[-K:]
    a.fill(0.)
    np.put_along_axis(a,idx,p*p,axis=1)
    return a,m.clip(-20,20)


def finish(fit,a,m):
    idx = np.argsort(-a,axis=1)[:,:2]
    fit.mult.fill(0.)
    for eps,penalty,steps in [(.0008,1.,450),(.0003,4.,420),(.00008,12.,400),
                              (.00002,32.,370),(0.,90.,260)]:
        fit.eps,fit.penalty = eps,penalty
        a,m = refine(fit,a,m,idx,steps)
        fit.mult += penalty*(expnorm(m[:K])@((features(a@fit.x)-fit.center)@fit.transform))
    fit.penalty = 0.
    return conserve(fit,a,m,idx)


def exchange(fit, a, m):
    # Keep most rows on their current segment. Reopen a few at a time
    # with candidate tracks chosen by the linearized joint objective.
    rng = np.random.default_rng(639)
    fit.penalty = .85
    fit.eps = .0004
    a,m = refine(fit,a,m,np.argsort(-a,axis=1)[:,:2],350)
    for it in range(17):
        f,dy,_ = fit.eval(a@fit.x,m)
        active = np.argsort(-a,axis=1)[:,:2]
        cost = dy@fit.x.T
        np.put_along_axis(cost,active,np.inf,axis=1)
        new = np.argsort(cost,axis=1)[:,:5]
        rows = rng.choice(K,5,replace=False)
        # Zero amplitudes have zero derivative and stay fixed.
        trial = np.column_stack((active,new))
        mask = np.zeros_like(trial,dtype=float)
        mask[:,:2] = 1.
        mask[rows] = 1.
        b,n = refine(fit,a,m,trial,95,mask)
        b,n = refine(fit,b,n,np.argsort(-b,axis=1)[:,:2],125)
        if fit.eval(b@fit.x,n)[0] < f:
            a,m = b,n
    return a,m


def local(fit,a,m):
    # Screen small changes in support by distance in space and kinetics,
    # and compare candidates only after re-equilibrating the scale masses.
    fit.power = 3
    fit.eps = .0002
    fit.penalty = 2.
    f = fit.x.reshape(-1,4,8).mean(1)
    f[:,4:] *= .5
    idx = np.argsort(-a,axis=1)[:,:2]
    a,m = refine(fit,a,m,idx,300)
    rng = np.random.default_rng(1902)
    for pos in rng.permutation(2*K)[:28]:
        i,j = divmod(pos,2)
        val,grad,_ = fit.eval(a@fit.x,m)
        old = idx[i,j]
        dist = ((f-f[old])**2).sum(1)
        dist[idx[i]] = np.inf
        near = np.argsort(dist)[:20]
        gain = (fit.x[old]-fit.x[near])@grad[i]
        chosen = near[np.argmax(gain/(dist[near]+.015))]
        trial = idx.copy()
        trial[i,j] = chosen
        b = a.copy()
        b[i,chosen],b[i,old] = b[i,old],0.
        b,n = refine(fit,b,m,trial,74)
        if fit.eval(b@fit.x,n)[0] < val:
            idx,a,m = trial,b,n
    return a,m


def design(fit):
    fit.penalty = .22
    if np.all(fit.x[:,3::8] == fit.x[:,3:4]):
        # With no enhancement the kinetic constraints vanish.
        return finish(fit,*search(fit,0))
    choices = [search(fit,i) for i in range(3)]
    fit.eps = 0
    choices.sort(key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
    fit.power = 2
    a,m = exchange(fit,*choices[0])
    fit.w = 1/np.square([1.1,1.35,.9,1.28,.43])
    for initial in [local(fit,a,m), (a,m), *choices]:
        fit.power = 14
        b,n = finish(fit,*initial)
        if np.max(np.abs(expnorm(n[:K])@features(b@fit.x)-fit.center)) < 1e-10:
            # On difficult studies redistribute the remaining approximation
            # error by the most stressed study-level budgets.
            caps = np.array([.00668,.00860,.00557,.00890,.00259])
            risk = np.max(fit.eval(b@fit.x,n,True)/caps)
            if risk > .835:
                fit.w = (.005/caps)**2
                fit.power = 24
                c,o = finish(fit,b,n)
                feasible = np.max(abs(expnorm(o[:K])@features(c@fit.x)-fit.center)) < 1e-10
                if feasible and np.max(fit.eval(c@fit.x,o,True)/caps) < risk:
                    return c,o
            return b,n
    raise RuntimeError("no feasible support")


def calibrate(x, questions, gates, slots):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        fit = Fit(x.numpy().reshape(4,-1,8),questions.numpy(),gates.numpy())
        a,m = design(fit)
    return torch.from_numpy(np.tile(np.log(a+1.e-22),(1,4))),torch.from_numpy(m)

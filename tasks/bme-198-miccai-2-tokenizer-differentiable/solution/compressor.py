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
    """Smooth the running maximum during support search only."""
    x = raw.copy()
    peak = np.zeros(x.shape[1])
    tape = []
    for t in range(1,4):
        d = raw[t,:,3] - raw[0,:,3] - peak
        if eps:
            r = np.sqrt(d*d + eps**2)
            tape.append(.5*(1+d/r))
            peak += .5*(d+r)
        else:
            tape.append(d>0)
            peak += d.clip(0)
        x[t,:,3] += 2.5*peak
    return x, tape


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
        self.w = 1/np.square([1.6,1.15,.95,1.1,.34])
        self.eps = 0.
        # Whiten the seven linear conservation conditions in track space.
        ids = [0,1,2,3,11,19,27]
        feat = self.x[:,ids]
        self.center = feat.mean(0)
        _, sv, vt = np.linalg.svd(feat-self.center,full_matrices=False)
        self.transform = np.eye(32)[:,ids] @ (vt.T * (np.sqrt(len(feat))/sv.clip(1.e-7)))
        self.basis = (self.x-self.x.mean(0))@self.transform
        self.goal = self.x.mean(0)@self.transform
        self.mult = np.zeros(7)
        self.penalty = 0.
        self.power = 1

    def eval(self, nodes, logits, report=False):
        m = np.concatenate([expnorm(logits[b]) for b in blocks])
        raw = (R @ nodes).reshape(L,4,8).transpose(1,0,2)
        x, tape = hold(raw,self.eps)
        z,y,d,p,u = moments(self.q,x,self.g*m)
        dz, dy, dd = z-self.ref[0], y-self.ref[1], d-self.ref[2]
        diff = dy[1:,:,3::4] - dy[:1,:,3::4]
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
        dt = diff*(wt*2/3)
        loss = (wz*(dz*dz).sum()+(dy*dr).sum()+(dd*dc).sum()+(diff*dt).sum())
        dr[1:,:,3::4] += dt
        dr[0,:,3::4] -= dt.sum(0)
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
        # Backpropagate all the way to the earliest peak and baseline.
        carry = 0.
        for t in (3,2,1):
            carry = carry + 2.5*dx[t,:,3]
            new = carry*tape[t-1]
            dx[t,:,3] += new
            dx[0,:,3] -= new
            carry -= new
        dn = R.T @ dx.transpose(1,0,2).reshape(L,32)
        if self.penalty:
            h = nodes@self.transform
            residual = m[:K]@h - self.goal
            lam = self.mult + self.penalty*residual
            loss += residual@(self.mult + lam)
            dn += m[:K,None]*(self.transform@lam)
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
        a,m = refine(fit,a,m,idx,105)
        fit.eps *= .7
    fit.eps = .00025
    for n in (5,4,3,2):
        a,m = refine(fit,a,m,np.argsort(-a,axis=1)[:,:n],200)
    return a,m


def conserve(fit,a,m,idx):
    # Finish on the constraint manifold with minimum-norm steps in
    # amplitudes and fine mass logits. No new support can be introduced.
    v = fit.basis[idx]
    p = np.sqrt(np.take_along_axis(a,idx,axis=1))
    for _ in range(32):
        w = expnorm(m[:K])
        h = np.einsum('ij,ijk->ik',p*p,v)
        r = w@h
        if np.linalg.norm(r) < 1.e-12:
            break
        da = (2*w[:,None]*p)[...,None]*(v-h[:,None])
        dm = w[:,None]*(h-r)
        j = np.vstack((da.reshape(-1,7),dm))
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
        fit.mult += penalty*(expnorm(m[:K])@(a@fit.basis))
    fit.penalty = 0.
    return conserve(fit,a,m,idx)


def exchange(fit, a, m):
    # Keep most rows on their current segment. Reopen a few at a time
    # with candidate tracks chosen by the linearized joint objective.
    rng = np.random.default_rng(639)
    fit.penalty = .85
    fit.eps = .0004
    a,m = refine(fit,a,m,np.argsort(-a,axis=1)[:,:2],350)
    for it in range(28):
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
        b,n = refine(fit,a,m,trial,120,mask)
        b,n = refine(fit,b,n,np.argsort(-b,axis=1)[:,:2],160)
        if fit.eval(b@fit.x,n)[0] < f:
            a,m = b,n
    return a,m


def polish(fit,a,m):
    # Discrete local search near either endpoint of each chosen segment.
    # Include nearby sites at different depths and re-fit the continuous
    # variables after each change before comparing costs.
    fit.power = 3
    fit.eps = .00025
    fit.penalty = 2.
    fit.mult.fill(0.)
    rng = np.random.default_rng(1902)
    x = fit.x
    features = x.reshape(-1,4,8).mean(1)
    features[:,4:] *= .45
    idx = np.argsort(-a,axis=1)[:,:2]
    a,m = refine(fit,a,m,idx,320)
    for pos in rng.permutation(2*K):
        i,j = divmod(pos,2)
        f,grad,_ = fit.eval(a@x,m)
        old = idx[i,j]
        dist = ((features-features[old])**2).sum(1)
        dist[idx[i]]=np.inf
        near = np.argsort(dist)[:12]
        improvement = (x[old]-x[near])@grad[i]
        chosen = near[np.argmax(improvement/(dist[near]+.01))]
        nxt = idx.copy()
        nxt[i,j] = chosen
        b = a.copy()
        b[i,chosen],b[i,old] = b[i,old],0.
        b,n = refine(fit,b,m,nxt,105)
        if fit.eval(b@x,n)[0] < f:
            idx,a,m = nxt,b,n
    fit.power = 32
    return finish(fit,a,m)


def design(fit):
    fit.penalty = .35
    choices = [search(fit,i) for i in range(5)]
    fit.eps = 0
    a,m = min(choices,key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
    fit.w = 1/np.square([1.3,1.42,.87,1.36,.30])
    fit.power = 2
    a,m = exchange(fit,a,m)
    fit.power = 7
    a,m = finish(fit,a,m)
    # When the worst-scan constraint is active, prioritize the largest
    # fraction of its budget, retaining the best feasible iterate.
    ceiling = np.array([.01150,.01355,.00736,.01140,.00290])
    risk = (fit.eval(a@fit.x,m,True)/ceiling).max()
    if risk > .73:
        fit.w = (ceiling/.005)**-2
        fit.power = 32
        b,n = finish(fit,a,m)
        if (fit.eval(b@fit.x,n,True)/ceiling).max() < risk:
            a,m = b,n
    if (fit.eval(a@fit.x,m,True)/ceiling).max() > .84:
        b,n = polish(fit,a,m)
        if (fit.eval(b@fit.x,n,True)/ceiling).max() < (fit.eval(a@fit.x,m,True)/ceiling).max():
            return b,n
    return a,m


def calibrate(x, questions, gates, slots):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        fit = Fit(x.numpy().reshape(4,-1,8),questions.numpy(),gates.numpy())
        a,m = design(fit)
    return torch.from_numpy(np.tile(np.log(a+1.e-22),(1,4))),torch.from_numpy(m)

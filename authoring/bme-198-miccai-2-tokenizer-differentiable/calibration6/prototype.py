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
        self.w = 1/np.square([1.5,1.2,.95,1.,1.1])
        self.eps = 0.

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
        wz,wl,wh,wj,wt = self.w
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
        return .5*loss, R.T @ dx.transpose(1,0,2).reshape(L,32), dm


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


def refine(fit, a, mass, idx, steps):
    support = fit.x[idx]
    start = np.sqrt(np.take_along_axis(a,idx,axis=1))
    start[start < .0001] = .033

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
    for count in [24,18,14,12,10,9,8,7]:
        _,dy,_ = fit.eval(a@fit.x,m)
        cost = dy@fit.x.T
        active = np.argsort(-a,axis=1)[:,:count]
        np.put_along_axis(cost,active,np.inf,axis=1)
        idx = np.column_stack([active,np.argsort(cost,axis=1)[:,:6]])
        a,m = refine(fit,a,m,idx,105)
        fit.eps *= .7
    fit.eps = .00025
    return refine(fit,a,m,np.argsort(-a,axis=1)[:,:6],300)


def design(fit):
    choices = [search(fit,i) for i in range(4)]
    fit.eps = 0
    a,m = min(choices,key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
    ratio = fit.eval(a@fit.x,m,True)/[.008,.008,.006,.007,.006]
    fit.w *= (ratio/ratio.mean())**1.5
    for eps in [.0006, .0001, 0.]:
        fit.eps = eps
        a,m = refine(fit,a,m,np.argsort(-a,axis=1)[:,:6],440)
    return a,m


def calibrate(x, questions, gates, slots):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        fit = Fit(x.numpy().reshape(4,-1,8),questions.numpy(),gates.numpy())
        a,m = design(fit)
    return torch.from_numpy(np.tile(np.log(a+1.e-22),(1,4))),torch.from_numpy(m)

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

K = 24
L = 42
R = np.vstack([np.eye(K).reshape(K//s, s, K).mean(1) for s in (1,2,4)])
blocks = [slice(0,24),slice(24,36),slice(36,42)]


def expnorm(z):
    a = np.exp(z-z.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def moments(j, x, probs):
    e = x[:, :4]
    # first and mixed second moments
    u = (x[:,:,None]*e[:,None,:]).reshape(len(x),32)
    c = np.exp(j @ e.T)*probs
    z = c.sum(1,keepdims=True)
    p = c/z
    y = p @ x
    d = (p @ u).reshape(-1,8,4) - y[:,:,None]*y[:,None,:4]
    return np.log(z),y,d,p,u


class Fit:
    def __init__(self, x, q, g, weights):
        self.x = x
        self.q = q
        self.g = g
        self.ref = moments(q,x,1/len(x))
        self.w = 1/np.square(weights)
        self.w /= self.w[0]

    def eval(self, nodes, logits, report=False):
        m = np.concatenate([expnorm(logits[b]) for b in blocks])
        a = np.repeat(self.g,[24,12,6],axis=1)*m
        x = R @ nodes
        z,y,d,p,u = moments(self.q,x,a)
        dz = z-self.ref[0]
        dy = y-self.ref[1]
        dd = d-self.ref[2]
        if report:
            return np.array([(v*v).mean()**.5 for v in (dz,dy[:,:3],dy[:,3:],dd)])
        wz,wl,wh,wj = self.w
        dr = dy*np.array([wl/3]*3+[wh/5]*5)
        dc = dd*(wj/32)
        loss = wz*(dz*dz).sum()+(dy*dr).sum()+(dd*dc).sum()
        dr -= (dc*y[:,None,:4]).sum(2)
        dr[:,:4] -= (dc*y[:,:,None]).sum(1)
        dc = dc.reshape(len(dy),32)
        b = dr @ x.T + dc @ u.T
        b = p*(b - (b*p).sum(1,keepdims=True)+wz*dz)
        du = (p.T @ dc).reshape(L,8,4)
        dx = p.T@dr + (du*x[:,None,:4]).sum(2)
        dx[:,:4] += b.T@self.q + (du*x[:,:,None]).sum(1)
        dm = b.sum(0)
        for r in blocks:
            dm[r] -= m[r]*dm[r].sum()
        return .5*loss, R.T @ dx, dm


def clusters(fit, seed):
    rng = np.random.default_rng(seed)
    x = fit.x
    v = x.copy()
    v[:,4:] *= .55
    dens = fit.ref[3].mean(0)**.7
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

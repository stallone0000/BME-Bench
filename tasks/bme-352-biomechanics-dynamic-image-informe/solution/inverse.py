import numpy as np
from scipy.special import expit
from td_mechHyp import predict


def simulate(s, z, finite, derivative):
    b, dim = z.shape
    delta = np.vstack((np.zeros(dim), np.eye(dim)*.001)) if derivative else np.zeros((1,dim))
    trials = z[:,None]+delta
    f = s['mean'][:,None]+np.einsum('bijk,btk->btij', s['modes'], trials)
    raw = predict(np.repeat(s['initial'],len(delta),axis=0),s['times'][:-1],
                  f.reshape(-1,5,98),finite)
    pred = raw.reshape(b,len(delta),-1)
    base = pred[:,0]
    if derivative:
        return base, ((pred[:,1:]-base[:,None])*1000).transpose(0,2,1)
    return base


# Observations in a damaged patch share an offset. Integrate the random
# intercept out, retaining information in within-patch differences.
from scipy.sparse import csr_matrix
def pooling(b):
    ids = np.arange(b*4*4*4*3).reshape(b,4,4,4,3)
    rows = np.repeat(np.repeat(ids,2,axis=2),2,axis=3).ravel()
    return csr_matrix((np.ones(len(rows)),(rows,np.arange(len(rows)))))


def precision(r, good, step, pool, A):
    if step < 2:
        w = np.minimum(1.,1.35/np.maximum(abs(r),1e-10))*good
        return A*w[...,None], None
    b = len(r)
    def sums(a):
        return (pool @ a.ravel()).reshape(b,-1,3)
    n,total,sq = sums(good.astype(float)), sums(r), sums(r*r)
    temp = [1.7,1.25,1.08][step-2] if step < 5 else 1.
    tau = temp**2
    var = tau+.45**2
    prior = 6.**2
    scale = 1/(n+var/prior)
    l0 = n*np.log(tau)+sq/tau
    l1 = n*np.log(var)+np.log1p(n*prior/var)+(sq-total**2*scale)/var
    ratio = l1-l0
    ratio[:,:,1:] = ratio[:,:,1:].sum(2,keepdims=True)
    prob = expit(-.85-.5*ratio)
    def spread(v):
        return (pool.T @ v.ravel()).reshape(b,-1,1)
    # Wrapped outliers can cut across branches within a patch. Guard
    # against treating these as high precision contrasts.
    jump = np.maximum((sq-total**2*scale)/np.maximum(n,1),1.)
    alpha = 1/np.maximum(1.,jump/3.)
    diag = spread(1-prob + prob*alpha*tau/var)
    corr = (prob*alpha*tau/var*scale).ravel()
    grouped = pool @ A.reshape(-1,38)
    precision_A = A*diag - (pool.T @ (corr[:,None]*grouped)).reshape(A.shape)
    energy = np.minimum(l0,l1+1.7).sum((1,2))
    return precision_A,energy


def fit(s, finite):
    b = len(s['initial'])
    raw = s['data'].reshape(b,-1)
    good = np.isfinite(raw)
    target = np.nan_to_num(raw)
    inv = good/np.broadcast_to(s['sigma'],s['data'].shape).reshape(b,-1)
    nuisance = s['design'].reshape(b,-1,22)*inv[...,None]
    z = np.zeros((b,38))
    eye = np.eye(38)
    length = np.full_like(s['data'],np.inf)
    length[...,1:] = s['period']
    wide = length.reshape(b,-1)>.25
    period = length.reshape(b,-1)*np.where(good,inv,1.)
    pool = pooling(b)
    for step in range(15):
        if step in (0,1,3,5,9):
            pred,J = simulate(s,z[:,:16],finite,True)
            A = np.concatenate((J*inv[...,None],nuisance),axis=-1)
        else:
            pred = simulate(s,z[:,:16],finite,False)
        r = (target-pred)*inv - (nuisance @ z[:,16:,None])[...,0]
        r -= np.where(np.isfinite(period),period,0.)*np.rint(r/period)
        keep = good & (wide | (step >= 4))
        r = r*keep
        Q,energy = precision(r,keep,max(0,step-4),pool,A)
        At = Q.transpose(0,2,1)
        normal = At @ A + eye
        if step == 14:
            break
        rhs = (At @ r[...,None])[...,0]-z
        update = np.linalg.solve(normal,rhs[...,None])[...,0]
        z += update*np.minimum(1., 2.1/np.maximum(abs(update[:,:16]).max(1,keepdims=True),1e-8))
        z[:,:16] = np.clip(z[:,:16],-2.35,2.35)
    cost = (z*z).sum(1)+np.linalg.slogdet(normal)[1]
    cost += energy
    return z[:,:16],cost


def invert(s):
    small,c0 = fit(s,False)
    full,c1 = fit(s,True)
    return np.column_stack((small,full,expit(.4*(c0-c1))))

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


def weights(r, good, step):
    # Start with a broad capture range. Estimate reliability separately
    # for the fraction map and the displacement pair on each acquisition tile.
    if step < 2:
        return np.minimum(1.,1.5/np.maximum(abs(r),1e-10))
    def tile(a):
        return a.reshape(len(a),4,4,2,4,2,3).sum((3,5))
    def reduce(a):
        agg = tile(a)
        agg[...,1:] = agg[...,1:].sum(-1,keepdims=True)
        return agg
    count = reduce(good)
    ss = reduce(r*r)
    temp = [1.7,1.35,1.1][step-2] if step<5 else 1.
    odds = 1.3+count*np.log(6/temp)-.5*ss*(temp**-2-6**-2)
    w = expit(odds)
    w = np.repeat(np.repeat(w,2,axis=2),2,axis=3)
    return .001+.999*w.reshape(r.shape)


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
    for step in range(13):
        if step in (0,1,3,5,9):
            pred,J = simulate(s,z[:,:16],finite,True)
            A = np.concatenate((J*inv[...,None],nuisance),axis=-1)
        else:
            pred = simulate(s,z[:,:16],finite,False)
        r = (target-pred)*inv - (nuisance @ z[:,16:,None])[...,0]
        r -= np.where(np.isfinite(period),period,0.)*np.rint(r/period)
        keep = good & (wide | (step >= 4))
        r = r*keep
        w = weights(r,keep,max(0,step-4))*keep
        At = (A*w[...,None]).transpose(0,2,1)
        normal = At @ A + eye
        rhs = (At @ r[...,None])[...,0]-z
        update = np.linalg.solve(normal,rhs[...,None])[...,0]
        z += update*np.minimum(1., 2.1/np.maximum(abs(update[:,:16]).max(1,keepdims=True),1e-8))
        z[:,:16] = np.clip(z[:,:16],-2.35,2.35)
    cost = (z*z).sum(1)+np.linalg.slogdet(normal)[1]
    cost += np.minimum(r*r,10.).sum(1)
    return z[:,:16],cost


def invert(s):
    small,c0 = fit(s,False)
    full,c1 = fit(s,True)
    return np.column_stack((small,full,expit(.4*(c0-c1))))

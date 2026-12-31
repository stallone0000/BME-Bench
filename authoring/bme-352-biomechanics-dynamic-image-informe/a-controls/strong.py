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
    # Graduated robust joint regression.
    if step < 2:
        return np.minimum(1.,1.345/np.maximum(abs(r),1e-10))
    return 1/(1+(r/2.385)**2)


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
    for step in range(18):
        if step in (0,1,3,5,9,13,17):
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
        if step == 17:
            break
        rhs = (At @ r[...,None])[...,0]-z
        update = np.linalg.solve(normal,rhs[...,None])[...,0]
        z += update*np.minimum(1., 2.1/np.maximum(abs(update[:,:16]).max(1,keepdims=True),1e-8))
        z[:,:16] = np.clip(z[:,:16],-2.35,2.35)
    cost = (z*z).sum(1)+np.linalg.slogdet(normal)[1]
    cost += 2.385**2*np.log1p((r/2.385)**2).sum(1)
    return z[:,:16],cost


def invert(s):
    small,c0 = fit(s,False)
    full,c1 = fit(s,True)
    return np.column_stack((small,full,expit(.4*(c0-c1))))

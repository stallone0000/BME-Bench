"""Joint fitting in source coordinates. Eliminate acquisition drift per trace."""
import numpy as np
from scipy.signal import lfilter
from utils.plant import M, FS


def features(p, data, jitter):
    u = data['u'][:, None, None]
    d = data['phase'][:, :-1, None] - jitter[:,None,None] - p[0] - u*p[1]
    d = (d + np.pi) % (2*np.pi) - np.pi
    v = (d/p[2])**2
    g = np.exp(-0.5*v)
    # Impulse and derivatives with respect to center and width.
    f = np.concatenate((-d*g, (1-v)*g, -d*g*v/p[2]), -1)
    return lfilter([1./FS], [1., -(1.-1./FS)], np.pad(f, ((0,0),(1,0),(0,0))), axis=1)


def normal(x, y, w, nuisance):
    # Local 10 gain coefficients, 15 shared shape increments.
    xtw = (w[..., None]*x).swapaxes(-1,-2)
    xz = xtw @ nuisance
    ztw = nuisance.T * w[..., None,:]
    pinv = np.linalg.solve(ztw @ nuisance + 1e-14*np.eye(nuisance.shape[-1]), ztw)
    proj = xtw - xz @ pinv
    return proj @ x, proj @ y, pinv


def fit(data):
    center, width = data['center'], data['width']
    u = data['u'][:,None,None]
    p = np.array([center, np.zeros(5), width])
    y = data['y']
    ok = np.isfinite(y[:,:,0])
    y = np.nan_to_num(y)
    std = data['sigma'][:,:,None]
    # Conditional likelihood given each first sample. Remove the transformed
    # affine baseline in every normal solve. Huber loss in innovation units.
    rho = data["rho"]
    def whiten(x):
        return x[:,1:]-rho*x[:,:-1]
    y = y[...,1:]-rho*y[...,:-1]
    std = std*np.sqrt(1-rho**2)
    nuisance = np.stack([np.ones(299),np.linspace(-1,1,299)],1)
    robust = 1/(1+(y/.112)**6)
    prior = np.array([center, np.zeros(5), width])
    precision = np.array([.25,.20,.1])[:,None]*width
    gains = np.zeros((8,10))
    trans = np.kron(M, np.eye(10))
    # Clock subspace has no constant or linear component in stress.
    clock = np.linalg.qr(np.column_stack([np.ones(len(u)),data['u']]), mode='complete')[0][:,2:]
    jitter = np.zeros(len(u))
    for step in range(14):
        f = whiten(features(p,data,jitter))
        basis = np.concatenate([f[:,:,:5], f[:,:,:5]*u],axis=-1)
        gain = M @ gains
        a = gain[None,:,:5] + u*gain[None,:,5:]
        dc = f[:,None,:,5:10]*a[:,:,None,:]
        dw = f[:,None,:,10:]*a[:,:,None,:]
        x = np.concatenate([np.broadcast_to(basis[:,None],dc.shape[:-1]+(10,)),
                            dc,dc*u[:,None],dw],-1)
        weights = ok[:,:,None]*robust/std**2
        local,obs,elim = normal(x,y[...,None],weights,nuisance)
        # Pull the six frontal rows back to two independent sources before fitting.
        H, b = local.sum(0), obs.sum(0)
        left = trans.T.reshape(80,12,10).transpose(1,0,2)
        linear = left @ H[:,:10,:]
        gg = linear[:,:,:10].transpose(1,0,2).reshape(80,120) @ trans
        gp = linear[:,:,10:].sum(0)
        mat = np.block([[gg,gp],[gp.T,H[:,10:,10:].sum(0)]])
        rhs = np.concatenate([(left @ b[:,:10]).sum(0), b[:,10:].sum(0)])[:,0]
        mat.flat[::96] += np.r_[np.full(80,1e-8), precision.ravel()**-2]
        rhs[80:] += ((prior-p)/precision**2).ravel()
        # A trigger displacement moves all five centers together.
        cross = local[:,:,:,10:15].sum(-1)
        gj = trans.T @ cross[:,:,:10].reshape(len(u),120).T
        pj = cross[:,:,10:].sum(1).T
        border = np.vstack((gj,pj)) @ clock
        jj = clock.T @ (cross[:,:,10:15].sum((1,2))[:,None]*clock)
        jr = clock.T @ (obs[:,:,10:15,0].sum((1,2)) - jitter/.026**2)
        mat = np.block([[mat,border],[border.T,jj+np.eye(len(u)-2)/.026**2]])
        update = np.linalg.solve(mat,np.r_[rhs,jr])
        gains = update[:80].reshape(8,10)
        dp = update[80:95].reshape(3,5)
        if step == 13:
            break
        jitter += clock @ update[95:]
        p += np.clip(dp,-.24*width,.24*width)
        p[:] = np.clip(p, prior - 2.7*precision, prior + 2.7*precision)
        estimate = basis @ (M @ gains).T
        estimate += (x[...,10:] @ dp.ravel()).swapaxes(1,2)
        estimate += dc.sum(-1).swapaxes(1,2)*(clock @ update[95:])[:,None,None]
        res = (y - estimate.swapaxes(1,2))[...,None]
        res -= nuisance @ (elim @ res)
        scale = max(1.345, 5.-step)
        robust = 1/np.maximum(1., np.abs(res[...,0])/(std*scale))
    return (*p,gains[:,:5],gains[:,5:])

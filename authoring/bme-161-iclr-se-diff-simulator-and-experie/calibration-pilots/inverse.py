"""Joint fitting in source coordinates. Eliminate acquisition drift per trace."""
import numpy as np
from scipy.signal import lfilter
from scipy.ndimage import uniform_filter1d, maximum_filter1d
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


def normal(x, y, w):
    # Remove the weighted constant from each differenced trace by a rank-one update.
    xtw = (w[..., None]*x).swapaxes(-1,-2)
    inv = 1/np.maximum(w.sum(-1,keepdims=True),1e-14)
    mean = xtw.sum(-1,keepdims=True)
    c = mean*inv[...,None]
    return (xtw @ x - c @ mean.swapaxes(-1,-2),
            xtw @ y - c * (w[...,None,:] @ y), w*inv)


def fit(data):
    center, width = data['center'], data['width']
    u = data['u'][:,None,None]
    p = np.array([center, np.zeros(5), width])
    y = data['y']
    ok = np.isfinite(y[:,:,0])
    y = np.nan_to_num(y)
    std = data['sigma'][:,:,None]
    # Motion steps are sparse in adjacent increments.
    y = np.diff(y)
    std = std*np.sqrt(2*(1-data['rho']))
    robust = 1/(1+(y/.112)**6)
    prior = np.array([center, np.zeros(5), width])
    precision = np.array([.25,.20,.1])[:,None]*width
    gains = np.zeros((8,10))
    trans = np.kron(M, np.eye(10))
    # Clock subspace has no constant or linear component in stress.
    clock = np.linalg.qr(np.column_stack([np.ones(len(u)),data['u']]), mode='complete')[0][:,2:]
    jitter = np.zeros(len(u))
    for step in range(8):
        f = np.diff(features(p,data,jitter), axis=1)
        basis = np.concatenate([f[:,:,:5], f[:,:,:5]*u],axis=-1)
        gain = M @ gains
        a = gain[None,:,:5] + u*gain[None,:,5:]
        dc = f[:,None,:,5:10]*a[:,:,None,:]
        dw = f[:,None,:,10:]*a[:,:,None,:]
        x = np.concatenate([np.broadcast_to(basis[:,None],dc.shape[:-1]+(10,)),
                            dc,dc*u[:,None],dw],-1)
        weights = ok[:,:,None]*robust/std**2
        local,obs,elim = normal(x,y[...,None],weights)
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
        if step == 7:
            break
        jitter += clock @ update[95:]
        p += np.clip(dp,-.24*width,.24*width)
        p[:] = np.clip(p, prior - 2.7*precision, prior + 2.7*precision)
        estimate = basis @ (M @ gains).T
        estimate += (x[...,10:] @ dp.ravel()).swapaxes(1,2)
        estimate += dc.sum(-1).swapaxes(1,2)*(clock @ update[95:])[:,None,None]
        res = y - estimate.swapaxes(1,2)
        z = np.abs((res-(elim*res).sum(-1,keepdims=True))/std)
        if step < 3:
            robust = 1/(1+(z/(6-step))**2)
        else:
            # A contaminated patch can have plausible individual increments.
            # Reject clusters together, retaining isolated clean QRS slopes.
            density = uniform_filter1d((z>3.5).astype(float),9,axis=-1)
            burst = maximum_filter1d(density,7,axis=-1) > .36
            robust = (~burst)/(1+(z/4.5)**6)
    return (*p,gains[:,:5],gains[:,5:])

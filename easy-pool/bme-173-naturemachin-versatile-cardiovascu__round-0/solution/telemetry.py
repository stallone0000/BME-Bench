"""Finite-duration inference with a persistent recorder profile."""
import numpy as np


def templates(a, p):
    # Current aperture applied to both sides of the memory element.
    K, C, L = a['atlas'].shape
    q = a['index'][p] - a['delay'][..., None]
    z = np.zeros((*q.shape[:2], K, C, q.shape[-1]))
    for h in (0, 1):
        u = q+h
        samples = a['atlas'][:, np.arange(C)[:, None], u.clip(0,L-1)]
        z += np.moveaxis(samples, 0, 2)*((u>=0)&(u<L))[:, :, None]
    return (z * (.5*a['gain'][:, :, None, :, None])).reshape(*z.shape[:3], -1)


def compile_sensor(a, p, initial):
    x = templates(a,p)
    if initial:
        means = x
    else:
        f = a['tap'][p][None, None, None, :, None, None]
        means = x[:, :, :, None, None]*f + x[:, None, None]*(1-f)
    # Last two state axes are always current contact, current morphology.
    flat = means.reshape(-1, x.shape[-1])
    mix = a['burstprob'][p]
    parts = []
    for prob, cov in zip([1-mix, mix], a['cov'][p]):
        R = np.linalg.inv(np.linalg.cholesky(cov))
        V = flat @ R.T
        offset = (-.5*np.einsum('ij,ij->i', V, V)).reshape(means.shape[:-1])
        offset += np.log(prob[:, None]) + np.log(np.diag(R)).sum()
        parts.append((R, (V @ R).T.copy(), offset.ravel()))
    return means.shape[:-1], parts


def likelihood(sensor, y):
    shape, parts = sensor
    pair = []
    for R, W, b in parts:
        u = y @ R.T
        l = y @ W
        l += b
        l -= .5*np.einsum('ij,ij->i', u, u)[:, None]
        pair.append(l)
    base = np.maximum(pair[0].max(1),pair[1].max(1))[:,None]
    for v in pair:
        np.exp(v-base,out=v)
    pair[0] += pair[1]
    return pair[0].reshape(len(y), *shape)


def unit(x):
    x /= x.reshape(len(x),-1).sum(1).reshape((-1,)+(1,)*(x.ndim-1))
    return x


def smooth(a, sensors, y):
    B,T,N = y.shape
    G,D,C = a['gain'].shape
    H = a['hazard'].shape[-1]
    K = len(a['atlas'])
    steps = []
    history = []
    # Axes episode, preset, contact, age, morphology.
    f = np.zeros((B,G,D,H,K))
    f[:,:,:,0] = (likelihood(sensors[-1], y[:,0]) *
                  a['prior'][:,None,None]*a['entry'][:,None]*a['init'])
    history.append(unit(f))
    for t in range(1,T):
        p = t%4
        e = likelihood(sensors[p], y[:,t])
        e *= a['cardio'][p][:,None,:]
        # Continuing contact only needs the diagonal blocks.
        same = np.moveaxis(np.diagonal(e, axis1=2, axis2=4), -1, 2).copy()
        e *= a['change'][p][:,None,:,None]
        jump = e.reshape(B,G,D*K,D*K)
        h = a['hazard'][p][...,None]
        leave = (f*h).sum(3).reshape(B,G,1,D*K)
        nxt = np.empty_like(f)
        nxt[:,:,:,0] = (leave @ jump).reshape(B,G,D,K)
        nxt[:,:,:,1:] = (f[:,:,:,:-1]*(1-h[:,:-1])) @ same
        f = unit(nxt)
        history.append(f)
        steps.append((jump,same,h))
    marg = np.empty((B,T,K))
    b = np.ones_like(f)
    for t in reversed(range(T)):
        marg[:,t] = unit((history[t]*b).sum((1,2,3)))
        if t:
            jump,same,h = steps.pop()
            at_entry = b[:,:,:,0].reshape(B,G,D*K,1)
            prev = (jump @ at_entry).reshape(B,G,D,1,K)*h
            prev[:,:,:,:-1] += (b[:,:,:,1:] @ same.swapaxes(-2,-1))*(1-h[:,:-1])
            b = unit(prev)
    return marg


def recover(a):
    sensors = [compile_sensor(a,p,False) for p in range(4)]
    sensors.append(compile_sensor(a,0,True))
    return np.concatenate([smooth(a,sensors,a['y'][i:i+128])
                           for i in range(0,len(a['y']),128)])

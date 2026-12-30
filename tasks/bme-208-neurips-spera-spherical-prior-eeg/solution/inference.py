"""Causal mixture filter for the differential front end."""
import numpy as np
import torch
from scipy.special import softmax
from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias


def geometry(r):
    sensor = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
    sensor.coeff.copy_(torch.tensor(r['coeff']))
    return sensor.lead_field(r['cap'], r['poles'])


def stationary(r):
    n, c = len(r['freq']), len(r['xyz'])
    var = np.r_[np.ones(2*n+2), np.zeros(c)]
    return np.zeros(len(var)), np.diag(var)


def advance(r, mean, cov):
    # State at first sample: Re, Im, gain and the capacitor levels.
    # Columns are independent standard normal coordinates plus an intercept.
    D = r['leads'][0]
    m, length = r['y'].shape[1:]
    alpha, eta, _, _ = r['dynamics']
    n, c = len(r['freq']), D.shape[1]
    k = n-2
    size = len(mean)
    w = size + 2*n*length + 2 + 1
    current = np.zeros((size, w))
    current[:, :size] = np.linalg.cholesky(cov + 1e-10*np.eye(size))
    current[:, -1] = mean
    live = np.column_stack((geometry(r), r['ocular'])) * r['amp'][0]
    pole = r['decay'] * np.exp(1j*np.pi*r['freq']/100)
    rot = np.block([[np.diag(pole.real), -np.diag(pole.imag)],
                    [np.diag(pole.imag), np.diag(pole.real)]])
    innovation = np.diag(np.tile(np.sqrt(1-r['decay']**2), 2))
    z, gain, base = np.split(current, [2*n, 2*n+2])
    obs = np.empty((m, length, w))
    clean = np.empty((length, k, w))
    for i in range(length):
        clean[i] = z[:k]
        v = live @ z[:n] + r['drive'][:, i] @ gain
        obs[:, i] = D @ (v-base)
        base = alpha*base + (1-alpha)*v
        z = rot @ z
        j = size + i*2*n
        z[:, j:j+2*n] += innovation
    # Gain dynamics at the next boundary use the next packet's eta.
    target = np.vstack([clean.reshape(-1, w), z, gain, base])
    return obs.reshape(m*length, w), target


def discrete(r, old, sites):
    # The clock and location share a renewal event.
    p = r['fault'][0]
    _, _, stay, lock = r['dynamics']
    count = int(r['gap'][0]) + 1
    loc = np.r_[np.full(len(sites)-1, p/(len(sites)-1)), 1-p]
    prior = np.broadcast_to(loc/count, (count, len(sites)))
    if old is None:
        return prior
    keep = old[:, sites] * stay
    return prior*(1-keep.sum()) + lock*keep + (1-lock)*keep.mean(0)


def whiten(lower, rhs):
    return torch.linalg.solve_triangular(torch.from_numpy(lower),
                                         torch.from_numpy(rhs), upper=False).numpy()


def update(r, obs, target, previous):
    D, y = r['leads'][0], r['y'][0]
    m, length = y.shape
    c = D.shape[1]
    gap = int(r['gap'][0])
    sites = np.r_[np.flatnonzero(D.any(0)), c]
    prior = discrete(r, previous, sites)
    pos = np.arange(m*length).reshape(m, length)
    valid = np.ones_like(y, bool)
    valid[m//2:, -gap:] = False
    lead, tick = np.nonzero(valid)
    idx = pos[valid] + np.arange(gap+1)[:, None]*(lead >= m//2)
    vals = y[valid]
    tick = idx % length

    # The same colored electrode noise appears in both banks and is
    # stored in the capacitor, even after the contact has changed.
    alpha = r['dynamics'][0]
    _, sd, rho = r['fault']
    lag = np.subtract.outer(np.arange(length), np.arange(length))
    filt = np.eye(length) - np.where(lag > 0, (1-alpha)*alpha**(lag-1), 0.)
    decay = (1-alpha)*alpha**np.arange(length-1, -1, -1)
    F = np.vstack([filt, decay])
    art = F @ (sd**2*rho**np.abs(lag)) @ F.T
    incidence = np.pad(D, ((0, 0), (0, 1)))[lead][:, sites].T
    V = obs[:, :-1] @ obs[:, :-1].T
    V.flat[::len(V)+1] += np.repeat(r['sigma'][0]**2, length)
    cov = V[idx[:, :, None], idx[:, None, :]][:, None] + (
        art[tick[:, :, None], tick[:, None, :]][:, None] *
        (incidence[:, :, None]*incidence[:, None, :]))
    root = np.linalg.cholesky(cov)
    residual = vals - obs[idx, -1]
    z = whiten(root, residual[:, None, :, None])[..., 0]
    ll = -.5*(z*z).sum(-1) - np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum(-1)
    weights = softmax(ll + np.log(prior))
    joint = np.zeros((gap+1, c+1))
    joint[:, sites] = weights

    # Moment matching of the filtered Gaussian mixture, including
    # between-hypothesis uncertainty. Discard only negligible mass.
    d, h = np.nonzero(weights > 1e-5)
    p = weights[d, h]
    p /= p.sum()
    cross = (obs[:, :-1] @ target[:, :-1].T)[idx[d]]
    site = np.eye(c+1)[sites[h], :c]
    cross[:, :, -c:] += (incidence[h]*art[tick[d], -1])[:, :, None]*site[:, None]
    a = whiten(root[d, h], cross)
    mu = (z[d, h, None] @ a)[:, 0]
    avg = p @ mu
    var = target[:, :-1] @ target[:, :-1].T
    var[-c:, -c:] += art[-1, -1]*(site.T*p) @ site
    var += ((mu-avg).T*p) @ (mu-avg)
    gram = (np.sqrt(p)[:, None, None]*a).reshape(-1, len(avg))
    var -= gram.T @ gram
    return target[:, -1]+avg, (var+var.T)*.5, joint


def filter_packet(net, r, G, initial=None):
    n, k = len(r['freq']), G.shape[1]
    b = int(r['index'][0])
    if b:
        mean, cov, last = net._history
        eta = r['dynamics'][1]
        ix = np.arange(2*n, 2*n+2)
        mean[ix] *= eta
        cov[ix, :] *= eta
        cov[:, ix] *= eta
        cov[ix, ix] += 1-eta**2
        if initial is not None:
            mean, cov = initial(r)
    else:
        mean, cov = stationary(r)
        last = None
    obs, target = advance(r, mean, cov)
    mu, var, joint = update(r, obs, target, last)
    split = k*r['y'].shape[-1]
    net._history = mu[split:].copy(), var[split:, split:].copy(), joint
    rng = np.random.default_rng(9123+b)
    root = np.linalg.cholesky(var[:split, :split]+1e-9*np.eye(split))
    noise = rng.normal(size=(32, split))
    noise = (noise-noise.mean(0))*np.sqrt(32/31)
    modes = (mu[:split]+noise @ root.T).reshape(32, -1, k)
    wave = (G*r['amp'][0, :k]) @ modes.transpose(0, 2, 1)
    wave /= np.maximum(1., np.abs(wave).max(1, keepdims=True)/14.999)
    return wave, joint.sum(1)[None], joint.sum(0)[None]


def reconstruct(net, r, G):
    return filter_packet(net, r, G)

"""Gate-local Gaussian inversion with predictive nuisance covariance.
Track the discrete posterior and propagate the continuous prior from
all known design changes. This avoids accumulating waveform errors.
"""
import numpy as np
from .inference import advance, discrete, stationary, update


def reconstruct(net, r, G):
    b = int(r['index'][0])
    n, k = len(r['freq']), G.shape[1]
    D = r['leads'][0]
    m, c = D.shape
    length = r['y'].shape[-1]
    alpha, eta, _, _ = r['dynamics']
    if b:
        cov, prev = net._design
        # Gain variance is stationary. Scale its cross blocks only.
        ix = np.arange(2*n, 2*n+2)
        cov[ix] *= eta
        cov[:, ix] *= eta
        cov[ix, ix] += 1-eta**2
    else:
        _, cov = stationary(r)
        prev = None
    obs, target = advance(r, np.zeros(len(cov)), cov)
    mu, posterior, joint = update(r, obs, target, prev)

    # Unconditional propagation, including the RC response to contacts.
    cut = k*length
    A = target[cut:, :-1]
    pred = A @ A.T
    _, sd, rho = r['fault']
    h = (1-alpha)*alpha**np.arange(length-1, -1, -1)
    R = sd**2 * rho**np.abs(np.subtract.outer(np.arange(length), np.arange(length)))
    sites = np.r_[np.flatnonzero(D.any(0)), c]
    prob = discrete(r, prev, sites).sum(0)
    idx = sites[:-1]+len(cov)-c
    pred[idx, idx] += prob[:-1]*(h @ R @ h)
    net._design = pred, joint

    root = np.linalg.cholesky(posterior[:cut, :cut]+1e-9*np.eye(cut))
    eps = np.random.default_rng(110+b).normal(size=(32, cut))
    draws = mu[:cut]+(eps-eps.mean(0))*np.sqrt(32/31) @ root.T
    wave = (G*r['amp'][0, :k]) @ draws.reshape(32, length, k).transpose(0, 2, 1)
    wave /= np.maximum(1., np.abs(wave).max(1, keepdims=True)/14.999)
    return wave, joint.sum(1)[None], joint.sum(0)[None]

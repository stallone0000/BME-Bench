"""NB empirical Bayes, alternating estimation of gains and adaptive spatial pooling."""

import numpy as np
import torch


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def softmax(x):
    return normalize(np.exp(x - x.max(-1, keepdims=True)))


def fit_path(evidence, path, base):
    # Fit a spatial bandwidth and amount of borrowing by predictive
    # log score on each site given its neighbours (diagonal removed).
    z = np.log(evidence[path] + 1e-100)
    z = np.clip(z - z.max(2, keepdims=True), -9, 0)
    length = path.shape[1]
    distance = np.abs(np.arange(length)[:, None] - np.arange(length))
    prior = np.log(base)
    pred = np.exp(z)
    best = -np.inf
    for width in (1.4, 3.0, 6.0, 11.0):
        kernel = np.exp(-distance / width) * (distance != 0)
        local = kernel @ z
        for power in (0.55, 1.0, 1.7):
            q = softmax(prior + power * local)
            score = np.log((q * pred).sum(-1)).sum()
            if score > best:
                best = score
                choice = q
    out = np.empty_like(evidence)
    out[path] = choice
    return out


def infer(p, t, a):
    x, d, b, paths, s = (a[k].numpy() for k in ("counts", "depth", "ambient", "paths", "spike"))
    good = x[0] >= 0
    x = x[:, good].astype(float)
    t = t[0].numpy()[good]
    s = s[good]
    gain = (s + 5) / (a["exposure"] + 5)
    grid = np.linspace(0.015, 0.615, 9)
    proto = (p.numpy()[:, None, :] * (1 - grid[:, None]) + grid[:, None] * b).reshape(-1, 96)[
        :, good
    ]
    n = len(x)
    bases = [np.ones(5) / 5, np.array([0.5, 0.25, 0.25]), np.ones(9) / 9]
    priors = [np.tile(base, (n, 1)) for base in bases]
    for it in range(6):
        if it < 3 or it == 4:
            logp = np.empty((n, len(proto)))
            for depth in np.unique(d):
                loc = d == depth
                mu = proto * depth * gain
                logp[loc] = x[loc] @ np.log(mu / (mu + t)).T - (t * np.log(mu + t)).sum(1)
            e = softmax(logp).reshape(n, 5, 3, 9)
        for j in range(3):
            l, r, f = priors
            if j == 0:
                local = np.einsum("nijk,nj,nk->ni", e, r, f)
            if j == 1:
                local = np.einsum("nijk,ni,nk->nj", e, l, f)
            if j == 2:
                local = np.einsum("nijk,ni,nj->nk", e, l, r)
            bases[j] = normalize(normalize(local * bases[j]).sum(0) + 50)
            fit = fit_path(local, paths[j], bases[j])
            priors[j] = 0.8 * fit + 0.2 * priors[j]
        l, r, f = priors
        q = normalize(np.einsum("nijk,ni,nj,nk->nijk", e, l, r, f).reshape(n, -1))
        expected = d[:, None] * (q @ proto)
        weight = t / (t + expected * gain)
        gain = ((weight * x).sum(0) + s + 5) / ((weight * expected).sum(0) + a["exposure"] + 5)
    q = q.reshape(n, 15, 9)
    return torch.from_numpy(normalize(q.sum(-1))), torch.from_numpy(q.sum(1) @ grid)

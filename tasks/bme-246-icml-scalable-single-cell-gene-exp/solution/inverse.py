"""Joint inference on intersecting paths of a sparse count assay."""

import numpy as np


def norm(x):
    return x / x.sum(-1, keepdims=True)


class Trace:
    """Messages arriving from both sides, excluding the local observation."""

    def __init__(self, index, base, hazard):
        self.index = index.T.copy()
        self.base = np.array(base)
        self.hazard = hazard
        self.message = np.broadcast_to(self.base, (index.size, len(base))).copy()

    def update(self, local):
        # The reset component has rank one. Its reversal in stationarity
        # has the same kernel, so scan both directions together.
        e = local[self.index]
        x = np.concatenate([e, e[::-1]], axis=1)
        predicted = np.empty_like(x)
        predicted[0] = self.base
        h = self.hazard
        for i in range(1, len(x)):
            predicted[i] = (1 - h) * norm(predicted[i - 1] * x[i - 1]) + h * self.base
        left, right = np.split(predicted, 2, axis=1)
        right = right[::-1]
        cavity = norm(left * right / self.base)
        self.message[self.index] = cavity

        # Boundary probability includes resets back into the same state.
        a = norm(left[:-1] * e[:-1])
        b = norm(right[1:] * e[1:])
        jump = h / (h + (1 - h) * (a * b / self.base).sum(-1))
        self.hazard = np.clip(0.45 * h + 0.55 * jump.mean(), 0.025, 0.45)
        totals = norm(cavity * e).sum((0, 1))
        self.base = norm(0.4 * self.base + 0.6 * norm(totals + 20))


def cartridge_groups(total):
    """Cluster log spectra from whole cartridges, invariant to lane swaps."""
    z = np.log(total + 2)
    z -= z.mean(1, keepdims=True)
    z -= z.mean(0)
    centers = [np.argmax((z*z).sum(1))]
    for _ in range(2):
        dist = ((z[:, None] - z[centers])**2).sum(2)
        centers.append(dist.min(1).argmax())
    means = z[centers]
    for _ in range(8):
        group = ((z[:, None] - means)**2).sum(2).argmin(1)
        for i in np.unique(group):
            means[i] = z[group == i].mean(0)
    return group


def normalize_logs(logs):
    return np.exp(logs - logs.max(-1, keepdims=True))


class Registration:
    """Exact paired source factor with temporal messages for the two readouts."""
    bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    def __init__(self, tags):
        self.shape = tags.shape[:2]
        match = tags[:, :, 0, self.bits[:, 0]] + tags[:, :, 1, self.bits[:, 1]]
        self.index_score = match.reshape(-1, 4) * np.log(.84/.16)
        flip = self.bits[:, None] != self.bits
        self.kernel = np.where(flip, .135, .865).prod(-1)

    def prepare(self, x, blocks, gains, templates, theta, band):
        # For a given unordered pair both lanes have identical capture/depth.
        # Thus centering by any function of a recorded half-row is harmless.
        parts = np.empty((2, len(x), len(templates)))
        for group, size, rows in blocks:
            mu = size*gains[group]*templates
            offset = -theta*np.log1p(mu/theta)
            slope = np.log(mu/(mu + theta))
            for b in (0, 1):
                keep = band == b
                parts[b, rows] = x[rows][:, keep] @ slope[:, keep].T + offset[:, keep].sum(1)
        mate = np.arange(len(x)) ^ 1
        ll = np.stack([parts[0, mate if a else slice(None)] +
                       parts[1, mate if b else slice(None)] for a,b in self.bits], 1)
        self.offset = ll.max(2)
        ll -= self.offset[:, :, None]
        self.table = np.exp(ll, out=ll)

    def smooth(self, score):
        x = normalize_logs(score).reshape(*self.shape, 4).transpose(1, 0, 2)
        e = np.concatenate([x, x[::-1]], 1)
        pred = np.ones_like(e)
        for j in range(1, len(e)):
            pred[j] = norm(e[j-1] * pred[j-1]) @ self.kernel
        left, right = np.split(pred, 2, 1)
        return norm(left*x*right[::-1]).transpose(1, 0, 2).reshape(-1, 4)

    def observe(self, prior):
        # Divide the phase posterior by the local evidence to avoid feeding
        # the tissue prior back into its own outgoing likelihood.
        mass = np.einsum('nks,ns->nk', self.table, prior)
        score = (self.offset + np.log(mass)).reshape(-1, 2, 4).sum(1)
        phase = self.smooth(self.index_score + score)
        coeff = np.repeat(phase, 2, axis=0) / mass
        return np.einsum('nks,nk->ns', self.table, coeff)


def estimate(p, theta, x, d, bg, indices, spike, exposure, pairs, band, tags):
    order = pairs.ravel()
    inverse = np.argsort(order)
    measured = x[0] >= 0
    x = x[order][:, measured].astype(float)
    d = d[order]
    theta = theta[measured]
    band = band[measured]
    spike = spike[measured]
    n = len(x)
    grid = np.linspace(.025, .70, 9)
    mix = p[:, None, :]*(1-grid[:, None]) + grid[:, None]*bg
    templates = mix.reshape(-1, len(bg))[:, measured]
    lineage, response, collection = inverse[indices]
    line = Trace(lineage, np.ones(5)/5, .14)
    resp = Trace(response, [.46, .27, .27], .15)
    bath = Trace(collection, np.ones(len(grid))/len(grid), .14)
    register = Registration(tags)

    total = x.reshape(len(pairs), -1, x.shape[-1]).sum(1)
    group = np.repeat(cartridge_groups(total), pairs.shape[1]*2)
    pools = [np.flatnonzero(group == i) for i in range(group.max()+1)]
    blocks = [(i, size, rows[d[rows] == size]) for i, rows in enumerate(pools)
              for size in np.unique(d[rows])]
    # Aggregate over pairs to estimate chemistry without needing hard registration.
    expected = d[:, None]*templates.mean(0)
    gains = np.ones((len(pools), x.shape[1]))
    for step in range(10):
        if step in (0, 2, 5):
            for i, rows in enumerate(pools):
                if not len(rows):
                    continue
                pred = expected[rows]
                avg = pred.reshape(-1, 2, x.shape[1]).mean(1)
                precision = theta / (theta + gains[i]*avg)
                obs = x[rows].reshape(-1, 2, x.shape[1]).mean(1)
                shared = (spike + 3)/(exposure + 3)
                gains[i] = ((precision*obs).sum(0) + 2*shared) / ((precision*avg).sum(0) + 2)
            register.prepare(x, blocks, gains, templates, theta, band)
        prior = (line.message[:, :, None]*resp.message[:, None]).reshape(n, 15)
        prior = (prior[:, :, None]*bath.message[:, None]).reshape(n, -1)
        ev = register.observe(prior).reshape(n, 5, 3, -1)
        state = np.einsum('nlrf,nf->nlr', ev, bath.message)
        line.update(np.einsum('nlr,nr->nl', state, resp.message))
        resp.update(np.einsum('nlr,nl->nr', state, line.message))
        bio = line.message[:, :, None]*resp.message[:, None]
        bath.update(np.einsum('nlrf,nlr->nf', ev, bio))
        if step in (1, 4, 9):
            post = norm((ev * bio[..., None] * bath.message[:, None, None]).reshape(n, -1))
            expected = d[:, None]*(post @ templates)
    post = post.reshape(n, 15, -1)
    return norm(post.sum(2))[inverse], (post.sum(1) @ grid)[inverse]

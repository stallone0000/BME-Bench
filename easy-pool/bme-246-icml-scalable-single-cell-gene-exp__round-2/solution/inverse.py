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


def chemistry(x, depth, cartridges):
    """Separate the within-cartridge buffer contrast from between-lot effects."""
    packets = x.reshape(-1, 4, x.shape[1]).sum(1)
    logx = np.log((packets + 1) / depth[::4, None])
    spectrum = logx.reshape(cartridges, -1, x.shape[1])
    residual = spectrum - spectrum.mean(1, keepdims=True)
    residual = residual.reshape(logx.shape)
    residual -= residual.mean(1, keepdims=True)
    v = np.linalg.eigh(residual.T @ residual)[1][:, -1]
    projection = residual @ v
    for _ in range(4):
        sign = (projection > 0).astype(int)
        contrast = (2*sign-1) @ logx / len(logx)
        if 0 < sign.sum() < len(sign):
            contrast = (logx[sign == 1].mean(0) - logx[sign == 0].mean(0))*.5
        adjusted = logx - (2*sign[:, None]-1)*contrast
        lot = cartridge_groups(np.exp(adjusted.reshape(spectrum.shape).mean(1))*250)
        which = np.repeat(lot, spectrum.shape[1])
        base = np.stack([adjusted[which == z].mean(0) for z in which])
        projection = (logx - base) @ (contrast - contrast.mean())
    return sign, np.repeat(which*2 + sign, 4)


class Registration:
    """Sum-product on the unknown readout maps with a persistent wiring bit."""
    a, b = np.indices((4,4)).reshape(2,16)
    slot = np.arange(4)[:,None]
    lookup = 4*(slot ^ a) + (slot ^ b)
    bits = np.array([a%2, b%2, a//2, b//2]).T

    def __init__(self, tags, buffer):
        self.c = len(tags)
        self.h = tags.shape[1]//2
        diff = (tags[...,1]-tags[...,0]).reshape(-1,4)
        self.index = ((1-2*buffer[:,None])*diff @ (self.bits-.5).T)*np.log(.84/.16)
        flip = self.bits[:,None] != self.bits
        self.kernel = np.where(flip, .17, .83).prod(-1)

    def prepare(self, x, blocks, gains, templates, theta, band):
        # Local likelihood is indexed by the two *recorded* slots. Each
        # combination can serve any of four cells with the same depth/gain.
        parts = np.empty((2,len(x),len(templates)))
        for group, size, rows in blocks:
            mu = size*gains[group]*templates
            offset = -theta*np.log1p(mu/theta)
            slope = np.log(mu/(mu + theta))
            for b in (0, 1):
                keep = band == b
                parts[b,rows] = x[rows][:,keep] @ slope[:,keep].T + offset[:,keep].sum(1)
        u,v = parts.reshape(2,-1,4,len(templates))
        ll = (u[:,:,None] + v[:,None]).reshape(-1,16,len(templates))
        self.offset = ll.max(2)
        ll -= self.offset[:,:,None]
        self.table = np.exp(ll,out=ll)

    def smooth(self, score):
        # Both possible cartridge polarities share the same motion kernel.
        # Retain the forward normalizers to compare their marginal likelihoods.
        logits = np.stack([score+self.index, score-self.index])
        logits = logits.reshape(2*self.c,self.h,16).transpose(1,0,2)
        shift = logits.max(2)
        e = np.exp(logits-shift[...,None])
        pred = np.ones_like(e)
        scale = shift.sum(0)
        for j in range(self.h):
            p = pred[j]*e[j]
            mass = p.sum(1)
            scale += np.log(mass)
            if j+1 < self.h:
                pred[j+1] = (p/mass[:,None]) @ self.kernel
        back = 1.
        for j in reversed(range(self.h)):
            pred[j] = norm(pred[j]*e[j]*back)
            back = norm(e[j]*back) @ self.kernel
        wire = norm(normalize_logs(scale.reshape(2,-1).T))
        both = pred.transpose(1,0,2).reshape(2,self.c,self.h,16)
        return np.einsum('pcij,cp->cij',both,wire).reshape(-1,16)

    def observe(self, prior):
        p = prior.reshape(-1,4,prior.shape[1])
        idx = np.arange(4)[:,None]
        mass = (p @ self.table.transpose(0,2,1))[:,idx,self.lookup]
        score = (self.offset[:,self.lookup] + np.log(mass)).sum(1)
        phase = self.smooth(score)
        # The slot lookup is its own inverse for each physical cell.
        coeff = (phase[:,None,:] / mass)[:,idx,self.lookup]
        return (coeff @ self.table).reshape(prior.shape)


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
    grid = np.linspace(.025, .825, 8)
    mix = p[:, None, :]*(1-grid[:, None]) + grid[:, None]*bg
    templates = mix.reshape(-1, len(bg))[:, measured]
    lineage, response, collection = inverse[indices]
    line = Trace(lineage, np.ones(5)/5, .14)
    resp = Trace(response, [.46, .27, .27], .15)
    bath = Trace(collection, np.ones(len(grid))/len(grid), .14)
    buffer, group = chemistry(x, d, len(pairs))
    register = Registration(tags, buffer)
    pools = [np.flatnonzero(group == i) for i in range(group.max()+1)]
    blocks = [(i, size, rows[d[rows] == size]) for i, rows in enumerate(pools)
              for size in np.unique(d[rows])]
    expected = d[:, None]*templates.mean(0)
    gains = np.ones((len(pools), x.shape[1]))
    for step in range(9):
        if step in (0, 2, 5):
            for i, rows in enumerate(pools):
                if not len(rows):
                    continue
                avg = expected[rows].reshape(-1,4,x.shape[1]).mean(1)
                precision = theta / (theta + gains[i]*avg)
                obs = x[rows].reshape(-1,4,x.shape[1]).mean(1)
                shared = (spike + 3)/(exposure + 3)
                gains[i] = ((precision*obs).sum(0) + .65*shared) / ((precision*avg).sum(0) + .65)
            register.prepare(x, blocks, gains, templates, theta, band)
        prior = (line.message[:, :, None]*resp.message[:, None]).reshape(n, 15)
        prior = (prior[:, :, None]*bath.message[:, None]).reshape(n, -1)
        ev = register.observe(prior).reshape(n, 5, 3, -1)
        state = np.einsum('nlrf,nf->nlr', ev, bath.message)
        line.update(np.einsum('nlr,nr->nl', state, resp.message))
        resp.update(np.einsum('nlr,nl->nr', state, line.message))
        bio = line.message[:, :, None]*resp.message[:, None]
        bath.update(np.einsum('nlrf,nlr->nf', ev, bio))
        if step in (1, 4, 8):
            post = norm((ev * bio[..., None] * bath.message[:, None, None]).reshape(n, -1))
            expected = d[:, None]*(post @ templates)
    post = post.reshape(n, 15, -1)
    return norm(post.sum(2))[inverse], (post.sum(1) @ grid)[inverse]

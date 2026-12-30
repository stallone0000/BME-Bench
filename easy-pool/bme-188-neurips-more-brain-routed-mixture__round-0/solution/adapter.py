"""Joint retinotopic reconstruction in the acquired temporal subspace."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, cg
from prf import create_prf_matrix


def spatial(p):
    kernels = []
    for gaze in p['gaze']:
        x, y = (p['xy'] + gaze).T
        a = create_prf_matrix(dict(angle=np.rad2deg(np.arctan2(y, x)),
                                   ecc=np.hypot(x, y), sigma=p['sigma']), 8, 3.5)
        kernels.append(a / a.sum(1)[:, None])
    return np.stack(kernels)


def subject_maps(p, tuning):
    return (spatial(p)[:, :, None, :] * tuning[None, :, :, None]).reshape(
        len(p['gaze']), len(tuning), -1)


def projector(p, r):
    # Marginalize absent frames before eliminating the nuisance subspace.
    idx, = np.where(r['keep'])
    b = p['rho'] ** np.diff(idx)
    q = np.eye(len(idx)) - np.diag(b, -1)
    q[1:] /= np.sqrt(1 - b*b)[:, None]
    z = q @ r['z'][idx]
    q -= z @ (np.linalg.pinv(z) @ q)
    return q


def faults(p, r, q):
    # Detect intermittent slice artifacts with the temporal prediction
    # residual. Remove smooth common physiology before pooling by slab.
    h = r['h'][:, r['keep']]
    y = r['y'][r['keep']]
    if y.shape[1] < 24:
        return np.zeros_like(y, dtype=bool)
    yy = y / p['noise']
    est = np.zeros_like(yy)
    proj = precision(p, slice(None))
    # Conservative temporal filter. Refit after removing impulse estimates.
    k = np.mean(h @ h.transpose(0, 2, 1), 0)
    f = q.T @ np.linalg.solve(np.eye(len(q)) + 12*q @ k @ q.T, q)
    diag = np.maximum(np.diag(f)[:, None], .01)
    for _ in range(7):
        z = est + .58 * proj(f @ (yy-est)) / diag
        strength = np.mean((z*p['noise']).reshape(len(y), -1, 24)**2, -1)**.5
        est = z * np.repeat(np.maximum(0, 1 - .26/(strength + 1e-9)), 24, 1)
    return np.repeat(strength > .65, 24, 1)


def temporal(p, r):
    q = projector(p, r)
    keep = r['keep']
    y = r['y'][keep].copy()
    bad = faults(p, r, q)
    t, = np.where(keep)
    for j in range(y.shape[1]):
        ok = ~bad[:, j]
        y[~ok, j] = np.interp(t[~ok], t[ok], y[ok, j])
    return q @ r['h'][:, keep], (q @ y) / p['noise']


class Missing:
    # Extra coordinates in the normal system for contaminated raw samples.
    def __init__(self, p, r, order):
        q = projector(p, r)
        mask = faults(p, r, q)[:, order]
        self.rows, self.cols = np.where(mask)
        self.scale = p['noise'][order][self.cols]**2 / 1.55**2
        self.q = q
        self.count = len(self.rows)
        self.diag = (q*q).sum(0)[self.rows] + self.scale
        self.y = (q @ r['y'][r['keep']])[:, order] / p['noise'][order]

    def forward(self, z):
        arr = np.zeros_like(self.y)
        arr[self.rows, self.cols] = z
        return self.q @ arr

    def back(self, a):
        return (self.q.T @ a)[self.rows, self.cols]



def precision(p, order):
    a = (p['modes'] / p['noise'][:, None])[order]
    l = cholesky(np.eye(a.shape[1]) + a.T @ a, lower=True)
    b = solve_triangular(l, a.T, lower=True)
    return lambda x: x - (x @ b.T) @ b


def invert(normal, rhs, precond, tol, steps):
    size = (rhs.size,)*2
    def lift(f):
        return LinearOperator(size, matvec=lambda v: f(v.reshape(rhs.shape)).ravel(), dtype=float)
    x, code = cg(lift(normal), rhs.ravel(), M=lift(precond), rtol=tol, maxiter=steps)
    if code < 0:
        raise ArithmeticError(code)
    return x.reshape(rhs.shape)


def calibrate(p):
    r = p['runs'][0]
    h, y = temporal(p, r)
    k = spatial(p)[r['options'][0, r['look']]]
    local = p['known'][r['slot']].reshape(len(k), 2, 64)
    ev = np.einsum('evp,ecp->evc', k, local)
    design = np.empty(y.shape + (2,))
    for g, mat in enumerate(h):
        use = p['group'] == g
        design[:, use] = (mat @ ev[:, use].reshape(len(ev), -1)).reshape(len(y), -1, 2)
    design /= p['noise'][None, :, None]
    prec = precision(p, slice(None))
    missing = Missing(p, r, slice(None))
    n = 2 * len(p['noise'])
    def adj(v):
        return np.einsum('tvc,tv->vc', design, prec(v))
    def gram(v):
        w = v[:n].reshape(-1, 2)
        a = prec(np.einsum('tvc,vc->tv', design, w) + missing.forward(v[n:]))
        return np.r_[np.einsum('tvc,tv->vc', design, a).ravel() + 2*v[:n],
                     missing.back(a) + missing.scale*v[n:]]
    inv = np.linalg.inv(np.einsum('tva,tvb->vab', design, design) + 2*np.eye(2))
    def pre(v):
        return np.r_[np.einsum('vab,vb->va', inv, v[:n].reshape(-1, 2)).ravel(), v[n:]/missing.diag]
    rhs = np.r_[adj(missing.y).ravel(), missing.back(prec(missing.y))]
    return invert(gram, rhs, pre, 1e-8, 60)[:n].reshape(-1, 2)


def sessions(p):
    order = np.argsort(p['group'])
    runs = []
    for r in p['runs']:
        h, y = temporal(p, r)
        runs.append((r, h, y[:, order]))
    return order, runs


def align(p, maps, order, runs):
    # Obtain partial event contrasts for registration. Pool spatial evidence
    # across each epoch, anchored on the first, tracked repetition.
    prec = precision(p, order)
    groups = np.bincount(p['group'])
    slices = [slice(a, a+b) for a, b in zip(np.cumsum(groups)-groups, groups)]
    shifts = []
    anchor = None
    prior = np.linalg.inv(p["cov"])
    filters = [m @ np.linalg.inv(m.T @ prec(m.T).T + 6*prior) for m in maps]
    for r, h, y in runs:
        response = np.empty((len(r['slot']), len(order)))
        for mat, sl in zip(h, slices):
            gram = mat.T @ mat
            filt = np.linalg.solve(gram + .14*np.eye(len(gram)), mat.T)
            response[:, sl] = (filt @ y[:, sl]) / np.maximum(np.diag(filt @ mat)[:, None], .05)
        b = prec(response)
        evidence = []
        for opt in (r['options'][:1] if anchor is None else r['options']):
            feats = np.empty((len(response), 128))
            for look, key in enumerate(opt):
                mask = r['look'] == look
                feats[mask] = b[mask] @ filters[key]
            feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-10)
            evidence.append(feats)
        evidence = np.stack(evidence)
        if anchor is None:
            anchor = evidence[0, np.argsort(r['slot'])]
        scores = (evidence * anchor[r['slot']]).sum(-1)
        shifts.append([scores[:, r['epoch'] == e].sum(1).argmax() for e in np.unique(r['epoch'])])
    return np.array(shifts, dtype=np.int64)


class Acquisition:
    def __init__(self, p, maps, order, runs, offsets):
        self.prec = precision(p, order)
        groups = np.bincount(p['group'])
        self.slices = [slice(a, a+b) for a, b in zip(np.cumsum(groups)-groups, groups)]
        n = len(runs[0][0]['slot'])
        self.shape = (n, 128)
        self.inverse_prior = np.linalg.inv(p['cov'])
        self.parts = []
        # Per-event diagonal blocks omit common noise and temporal cross terms.
        blocks = np.tile(self.inverse_prior, (n, 1, 1))
        grams = {}
        for (r, h, y), bias in zip(runs, offsets):
            keys = r['options'][bias[r['epoch']], r['look']]
            bundle = []
            for key in np.unique(keys):
                idx, = np.where(keys == key)
                slots = r['slot'][idx]
                a = maps[key]
                bundle.append((idx, slots, a))
                if key not in grams:
                    grams[key] = np.stack([a[s].T @ a[s] for s in self.slices])
                scales = (h[:, :, idx]**2).sum(1)
                blocks[slots] += (scales.T @ grams[key].reshape(len(h), -1)).reshape(len(idx), 128, 128)
            self.parts.append((h, y, bundle, Missing(p, r, order)))
        self.inv = np.linalg.inv(blocks)

    def split(self, v):
        k = int(np.prod(self.shape))
        coords = np.split(v[k:], np.cumsum([m.count for _, _, _, m in self.parts])[:-1])
        return v[:k].reshape(self.shape), coords

    def adjoint(self, v=None):
        extra = []
        x, coords = self.split(v) if v is not None else (None, [None]*len(self.parts))
        out = np.zeros(self.shape) if x is None else x @ self.inverse_prior
        for (h, y, bundle, m), z in zip(self.parts, coords):
            beta = np.empty((self.shape[0], y.shape[1]))
            if x is None:
                residual = self.prec(m.y)
                extra.append(m.back(residual))
            else:
                signal = np.empty_like(y)
                for idx, slots, a in bundle:
                    beta[idx] = x[slots] @ a.T
                for mat, s in zip(h, self.slices):
                    signal[:, s] = mat @ beta[:, s]
                residual = self.prec(signal + m.forward(z))
                extra.append(m.back(residual) + m.scale*z)
            for mat, s in zip(h, self.slices):
                beta[:, s] = mat.T @ residual[:, s]
            for idx, slots, a in bundle:
                out[slots] += beta[idx] @ a
        return np.concatenate([out.ravel()] + extra)

    def solve(self):
        def precond(v):
            x, coords = self.split(v)
            terms = [z/m.diag for z, (_, _, _, m) in zip(coords, self.parts)]
            return np.concatenate([np.einsum('nij,nj->ni', self.inv, x).ravel()] + terms)
        return self.split(invert(self.adjoint, self.adjoint(), precond, 1e-5, 135))[0]


def recover(p, maps):
    order, runs = sessions(p)
    a = (maps / p['noise'][None, :, None])[:, order, :].copy()
    offsets = align(p, a, order, runs)
    return offsets, Acquisition(p, a, order, runs, offsets).solve()

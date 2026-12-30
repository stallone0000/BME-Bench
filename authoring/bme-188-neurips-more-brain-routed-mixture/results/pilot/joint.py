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


def temporal(p, r):
    # Marginalize absent frames before eliminating the nuisance subspace.
    idx, = np.where(r['keep'])
    b = p['rho'] ** np.diff(idx)
    q = np.eye(len(idx)) - np.diag(b, -1)
    q[1:] /= np.sqrt(1 - b*b)[:, None]
    z = q @ r['z'][idx]
    q -= z @ (np.linalg.pinv(z) @ q)
    return q @ r['h'][:, idx], (q @ r['y'][idx]) / p['noise']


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
    def adj(v):
        return np.einsum('tvc,tv->vc', design, prec(v))
    def gram(w):
        return adj(np.einsum('tvc,vc->tv', design, w)) + 2*w
    inv = np.linalg.inv(np.einsum('tva,tvb->vab', design, design) + 2*np.eye(2))
    return invert(gram, adj(y), lambda w: np.einsum('vab,vb->va', inv, w), 1e-8, 35)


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
            self.parts.append((h, y, bundle))
        self.inv = np.linalg.inv(blocks)

    def adjoint(self, x=None):
        out = np.zeros(self.shape) if x is None else x @ self.inverse_prior
        for h, y, bundle in self.parts:
            beta = np.empty((self.shape[0], y.shape[1]))
            if x is None:
                residual = self.prec(y)
            else:
                signal = np.empty_like(y)
                for idx, slots, a in bundle:
                    beta[idx] = x[slots] @ a.T
                for mat, s in zip(h, self.slices):
                    signal[:, s] = mat @ beta[:, s]
                residual = self.prec(signal)
            for mat, s in zip(h, self.slices):
                beta[:, s] = mat.T @ residual[:, s]
            for idx, slots, a in bundle:
                out[slots] += beta[idx] @ a
        return out

    def solve(self):
        def precond(x):
            return np.einsum('nij,nj->ni', self.inv, x)
        return invert(self.adjoint, self.adjoint(), precond, 2e-6, 140)


def recover(p, maps):
    order, runs = sessions(p)
    a = (maps / p['noise'][None, :, None])[:, order, :].copy()
    offsets = align(p, a, order, runs)
    return offsets, Acquisition(p, a, order, runs, offsets).solve()

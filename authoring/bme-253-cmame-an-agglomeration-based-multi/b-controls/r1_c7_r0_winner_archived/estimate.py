import numpy as np
from scipy.linalg import solve
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

import sheet


# Parameters are center x/y, log peak, two log widths, and shear.
_SPOT_MEAN = np.array([0., 0., np.log(.51), np.log(1.15), np.log(1.15), 0.])
_SPOT_PRECISION = np.array([0., 0., 21., 10., 10., 9.])
_LINEAR = 0
_PHYSICAL = 1
_FIXED_JACOBIAN = 2

def _spots(p, x, y, derivatives=False, saturated=True):
    cx, cy, amp, wx, wy, shear = p.T[:, None, :]
    dx, dy = x[:, None] - cx, y[:, None] - cy
    a = dx * np.exp(-wx)
    b = (dy - shear * dx) * np.exp(-wy)
    parts = np.exp(amp - .5 * (a*a + b*b))
    total = parts.sum(axis=1)
    q = np.minimum(total, .8) if saturated else total
    if not derivatives:
        return q
    jac = np.stack((a*np.exp(-wx) - b*shear*np.exp(-wy),
                    b*np.exp(-wy), np.ones_like(a), a*a, b*b,
                    b*dx*np.exp(-wy)), axis=2)
    jac *= parts[:, :, None]
    if saturated:
        jac[total >= .8] = 0.
    return q, jac.reshape(len(x), -1)


def _geometry(p, differentiate=False):
    """Soft bounds on principal widths and center separation."""
    s = np.exp(2*p[:, 3])
    t = np.exp(2*p[:, 4])
    h = p[:, 5]
    cov = np.empty((len(p), 2, 2))
    cov[:, 0, 0], cov[:, 0, 1] = s, s*h
    cov[:, 1, 0], cov[:, 1, 1] = s*h, t+s*h*h
    eigenvalues, axes = np.linalg.eigh(cov)
    widths = .5*np.log(eigenvalues)
    offsets = widths - np.clip(widths, np.log(.54), np.log(2.06))
    i, j = np.triu_indices(len(p), 1)
    separation = p[i, :2] - p[j, :2]
    dist = np.linalg.norm(separation, axis=1)
    overlap = np.minimum(0., dist - 2.86)
    penalty = np.concatenate((offsets.ravel() / .085, overlap / .18))
    if not differentiate:
        return penalty
    jp = np.zeros((len(p), 2, len(p), 6))
    j0, j1 = axes[:, 0, :], axes[:, 1, :]
    a = j0 + h[:, None]*j1
    idx = np.arange(len(p))
    jp[idx, :, idx, 3] = s[:, None]*a*a / eigenvalues
    jp[idx, :, idx, 4] = t[:, None]*j1*j1 / eigenvalues
    jp[idx, :, idx, 5] = s[:, None]*a*j1 / eigenvalues
    jp *= (offsets != 0)[:, :, None, None] / .085
    js = np.zeros((len(i), len(p), 6))
    slope = separation * ((overlap != 0) / np.maximum(dist, .001) / .18)[:, None]
    js[np.arange(len(i)), i, :2] = slope
    js[np.arange(len(i)), j, :2] = -slope
    return penalty, np.concatenate((jp.reshape(2*len(p), -1),
                                     js.reshape(len(i), 6*len(p))))


class _Replay:
    def __init__(self, n, dt, rx, ry, blur, u, w):
        self.k = 100 * dt
        self.dw = 40 * dt / (1 + 4 * dt)
        self.decay = 1 / (1 + 4 * dt)
        m, a = sheet.operators(n, rx, ry)
        self.step = splu(a.tocsc()).solve(m.toarray())
        self.input = np.ascontiguousarray(self.step.reshape(4*n*n, n*n, 4).sum(axis=2))
        camera = sheet.camera(n, blur)
        self.read = camera @ self.step.reshape(n*n, 4, -1).mean(axis=1)
        first = camera @ self.input.reshape(n*n, 4, n*n).mean(axis=1)
        second = self.read @ self.input
        third = self.read @ (self.step @ self.input)
        # Nominal gains suffice to search the template bank and seed the fit.
        self.linear = np.ascontiguousarray(np.vstack((first, 1.23*second, 1.48*third)))
        self.first = first
        self.base_u = []
        for _ in range(3):
            w, ion = sheet.reaction(u, w, dt)
            u = self.step @ (u - self.k * ion)
            self.base_u.append(u)
        self.baseline = np.vstack([
            camera @ v.reshape(n*n, 4, -1).mean(axis=1) for v in self.base_u
        ])
        self.step, self.input, self.read, self.first, self.linear = (
            np.asfortranarray(m, dtype=np.float32) for m in
            (self.step, self.input, self.read, self.first, self.linear)
        )
        self.base_u = [v.astype(np.float32) for v in self.base_u]

    def predict(self, q, col, jac=None):
        # Propagate differences from the no-stimulus trajectory. The recovery
        # difference at the third step contains contributions from both d1 and d2.
        k = 19.5 * self.k
        v1, v2 = self.base_u[0][:, col], self.base_u[1][:, col]
        q = q.astype(np.float32)
        d1 = self.input @ q
        r1 = (1 - self.k*self.dw -
              k * (3*v1*v1 - 2.026*v1 + .013
                   + d1*(3*v1 - 1.013 + d1))) * d1
        d2 = self.step @ r1
        r2 = (1 - self.k*self.dw -
              k * (3*v2*v2 - 2.026*v2 + .013
                   + d2*(3*v2 - 1.013 + d2))) * d2 - self.k*self.dw*self.decay*d1
        values = np.concatenate((self.first @ q, self.read @ r1, self.read @ r2))
        if jac is None:
            return values
        u1, u2 = v1 + d1, v2 + d2
        g1 = 1 - self.k*self.dw - k*(3*u1*u1 - 2.026*u1 + .013)
        g2 = 1 - self.k*self.dw - k*(3*u2*u2 - 2.026*u2 + .013)
        jac = np.asfortranarray(jac, dtype=np.float32)
        j1 = self.input @ jac
        jr1 = g1[:, None] * j1
        j2 = self.step @ jr1
        jr2 = g2[:, None] * j2 - self.k*self.dw*self.decay*j1
        return values, np.vstack((self.first @ jac, self.read @ jr1, self.read @ jr2))


class _Fit:
    def __init__(self, replay, col, observed, plane, noise, x, y):
        self.replay, self.col = replay, col
        self.good = np.isfinite(observed)
        self.data = observed[self.good] / noise
        self.plane = plane[self.good]
        self.linear = np.asfortranarray(replay.linear[self.good] / noise)
        self.noise = noise
        self.x, self.y = x, y
        self.bias_precision = (noise / np.tile([.027, .044, .044], 3))**2
        self.bias_ridge = np.diag(self.bias_precision)
        self.gram = self.plane.T @ self.plane + self.bias_ridge
        self.bias = solve(self.gram, self.plane.T @ self.data, assume_a='pos')

    def residual(self, values, bias, cutoff):
        if cutoff:
            for _ in range(3):
                r = self.data - values - self.plane @ bias
                weights = 1 / np.sqrt(1 + (r / cutoff)**2)
                weighted_plane = self.plane.T * weights
                shift = solve(weighted_plane @ self.plane + self.bias_ridge,
                              weighted_plane @ r - self.bias_precision*bias, assume_a='pos')
                bias = bias + shift
            r = self.data - values - self.plane @ bias
            t = np.sqrt(1 + (r / cutoff)**2)
            return r, 1/t, bias, np.sum(r*r / (1 + t)) + .5*(self.bias_precision @ (bias*bias))
        # Gaussian inliers with a broad, heavy-tailed contamination component.
        for _ in range(4):
            r = self.data - values - self.plane @ bias
            weight, _ = self.inliers(r)
            weighted_plane = self.plane.T * weight
            shift = solve(weighted_plane @ self.plane + self.bias_ridge,
                          weighted_plane @ r - self.bias_precision*bias, assume_a='pos')
            bias = bias + shift
        r = self.data - values - self.plane @ bias
        weight, loss = self.inliers(r)
        return r, weight, bias, loss.sum() + .5*(self.bias_precision @ (bias*bias))

    @staticmethod
    def inliers(r):
        core = np.exp(-.5*r*r)
        tail = .0075 / (1 + (r / 8)**2)
        likelihood = core + tail
        return (core + tail * (2 / (64 + r*r))) / likelihood, -np.log(likelihood)

    def values(self, dose, model=_PHYSICAL):
        if model != _LINEAR:
            return self.replay.predict(dose, self.col)[self.good] / self.noise
        return self.linear @ dose.astype(np.float32)

    def merit(self, p, cutoff):
        _, _, _, score = self.residual(
            self.values(_spots(p, self.x, self.y)), self.bias, cutoff
        )
        d = p - _SPOT_MEAN
        g = _geometry(p)
        return score + .5*(np.sum(d*d*_SPOT_PRECISION) + g @ g)

    def normal_equations(self, jac, residual, weight):
        # Eliminate the nine affine camera coefficients from the joint system.
        weighted_jac = jac.T * weight
        weighted_plane = self.plane.T * weight
        projection = solve(weighted_plane @ self.plane + self.bias_ridge,
                           weighted_plane @ jac, assume_a='pos')
        hessian = weighted_jac @ jac - (weighted_jac @ self.plane) @ projection
        return hessian, weighted_jac @ residual

    def fit(self, p, iterations, cutoff, model=_LINEAR):
        damping = .05
        lo = np.array([0., 0., np.log(.20), np.log(.51), np.log(.48), -1.65])
        hi = np.array([self.x.max()+.5, self.y.max()+.5, np.log(.85),
                       np.log(2.28), np.log(2.28), 1.65])
        prior = np.tile(_SPOT_PRECISION, len(p))
        center = np.tile(_SPOT_MEAN, len(p))
        q, jac = _spots(p, self.x, self.y, True)
        if model == _PHYSICAL:
            values, jac = self.replay.predict(q, self.col, jac)
            values, jac = values[self.good]/self.noise, jac[self.good]/self.noise
        else:
            values = self.values(q, model)
            jac = self.linear @ jac.astype(np.float32)
        r, weight, self.bias, cost = self.residual(values, self.bias, cutoff)
        for it in range(iterations):
            delta = p.ravel() - center
            hess, grad = self.normal_equations(jac, r, weight)
            hess.flat[::len(hess)+1] += prior
            geometry, gj = _geometry(p, True)
            hess += gj.T @ gj
            grad -= prior*delta + gj.T @ geometry
            penalized = cost + .5*(prior @ (delta*delta) + geometry @ geometry)
            diagonal = np.maximum(hess.diagonal(), 1)
            for _ in range(5):
                hess.flat[::len(hess)+1] += damping * diagonal
                update = solve(hess, grad, assume_a='pos').reshape(p.shape)
                hess.flat[::len(hess)+1] -= damping * diagonal
                length = np.max(np.abs(update) / [1.45, 1.45, .52, .52, .52, .62])
                update /= max(1., length)
                new = np.clip(p + update, lo, hi)
                dose = _spots(new, self.x, self.y)
                v = self.values(dose, model)
                nr, nw, nb, nc = self.residual(v, self.bias, cutoff)
                nd = new.ravel() - center
                ng = _geometry(new)
                if nc + .5*(prior @ (nd*nd) + ng @ ng) <= penalized:
                    break
                damping *= 5
            else:
                break
            change = np.max(np.abs(new-p))
            p, r, weight, self.bias, cost = new, nr, nw, nb, nc
            if change < .002 or it == iterations - 1:
                break
            damping = max(.0003, damping*.32)
            q, jac = _spots(p, self.x, self.y, True)
            if model == _PHYSICAL:
                _, jac = self.replay.predict(q, self.col, jac)
                jac = jac[self.good]/self.noise
            else:
                jac = self.linear @ jac.astype(np.float32)
        return p


def _refine_footprints(fit, p):
    """Allow small localized skew and tail corrections to the ellipses."""
    x, y = fit.x, fit.y
    cx, cy, amp, wx, wy, shear = p.T[:, None, :]
    dx, dy = x[:, None]-cx, y[:, None]-cy
    a = dx*np.exp(-wx)
    b = (dy-shear*dx)*np.exp(-wy)
    a2, b2 = a*a, b*b
    spot = np.exp(amp - .5*(a2+b2))
    # Gaussian-weighted polynomials span the leading departures from an ellipse.
    a2c, b2c = a2-.5, b2-.5
    shapes = np.stack((a*(a2-1.5)/1.8, b*(b2-1.5)/1.8,
                       a2c*b, b2c*a,
                       (a2*(a2-3)+.75)/3, (b2*(b2-3)+.75)/3,
                       a2c*b2c, a*b*(a2-1.5)/2, a*b*(b2-1.5)/2), axis=2)
    basis = (shapes*spot[:, :, None]).reshape(len(x), -1)
    coeff = np.zeros(basis.shape[1])
    regularization = np.tile([450, 450, 450, 450, 650, 650, 650, 650, 650], len(p))
    prior = np.tile(_SPOT_PRECISION, len(p))
    q = np.minimum(spot.sum(axis=1), .8)
    for _ in range(2):
        model, local = _spots(p, x, y, True, saturated=False)
        raw = model + basis @ coeff
        jac = np.column_stack((local, basis))
        jac[(raw <= 0) | (raw >= .8)] = 0.
        values, j = fit.replay.predict(q, fit.col, jac)
        residual, weight, fit.bias, loss = fit.residual(
            values[fit.good]/fit.noise, fit.bias, None
        )
        hess, grad = fit.normal_equations(j[fit.good]/fit.noise, residual, weight)
        geo, gj = _geometry(p, True)
        size = p.size
        delta = (p-_SPOT_MEAN).ravel()
        hess[:size, :size] += gj.T @ gj
        hess.flat[::len(hess)+1] += np.r_[prior, regularization] + 1e-3*hess.diagonal() + .001
        grad[:size] -= prior*delta + gj.T @ geo
        grad[size:] -= regularization*coeff
        loss += .5*(prior @ (delta*delta) + geo @ geo + regularization @ (coeff*coeff))
        update = solve(hess, grad, assume_a='pos')
        dp = update[:size].reshape(p.shape)
        ratio = max(1., np.max(np.abs(dp) / [.25, .25, .20, .19, .19, .22]))
        for scale in (1/ratio, .5/ratio, .25/ratio):
            candidate = p + scale*dp
            candidate[:, :2] = np.clip(candidate[:, :2], 0., [x.max()+.5, y.max()+.5])
            c = coeff + scale*update[size:]
            dose = np.clip(_spots(candidate, x, y, saturated=False) + basis @ c, 0., .8)
            _, _, bias, cost = fit.residual(fit.values(dose), fit.bias, None)
            d, g = (candidate-_SPOT_MEAN).ravel(), _geometry(candidate)
            cost += .5*(prior @ (d*d) + g @ g + regularization @ (c*c))
            if cost <= loss:
                p, coeff, q, fit.bias = candidate, c, dose, bias
                break
        else:
            break
    return q


def _append(fit, p, bank, norm2, shapes, model):
    x, y = fit.x, fit.y
    residual, _, fit.bias, _ = fit.residual(
        fit.values(_spots(p, x, y), model), fit.bias, 3.)
    score = bank.T @ np.clip(residual, -22., 22.).astype(np.float32)
    merit = score / np.sqrt(norm2 + 18)
    for cx, cy in p[:, :2]:
        merit[np.tile((x-cx)**2 + (y-cy)**2 < 2.1**2, len(shapes))] = -np.inf
    i = np.argmax(merit)
    shape, cell = divmod(i, len(x))
    height = np.clip(score[i] / max(norm2[i], 1e-12), .24, .68)
    return np.vstack((p, np.r_[x[cell], y[cell], np.log(height), shapes[shape]]))


def _repair(fit, p, bank, norm2, shapes):
    """Try moving weak contacts or splitting broad contacts into a pair."""
    if len(p) < 2:
        return p
    x, y = fit.x, fit.y
    for _ in range(2):
        original_bias = fit.bias
        base = fit.merit(p, 3.)
        full = _spots(p, x, y)
        without = [np.delete(p, i, axis=0) for i in range(len(p))]
        support = []
        for other in without:
            effect = fit.linear @ (full - _spots(other, x, y)).astype(np.float32)
            support.append(np.linalg.norm(effect))
        weak = np.argsort(support)[:2]
        proposals = []
        for i in weak:
            candidate = _append(fit, without[i], bank, norm2, shapes, _PHYSICAL)
            if np.linalg.norm(candidate[-1, :2] - p[i, :2]) > 1.4:
                proposals.append(candidate)
            for j, spot in enumerate(p):
                if i == j:
                    continue
                sx, sy = np.exp(spot[3:5])
                shear = spot[5]
                cov = np.array([[sx*sx, shear*sx*sx],
                                [shear*sx*sx, sy*sy + (shear*sx)**2]])
                var, axes = np.linalg.eigh(cov)
                if var[1] < 1.37**2:
                    continue
                shift = 1.48 * axes[:, 1]
                pair = np.repeat(spot[None, :], 2, axis=0)
                pair[:, :2] += np.stack((-shift, shift))
                pair[:, :2] = np.clip(pair[:, :2], 0.03, [x.max()+.47, y.max()+.47])
                if np.linalg.norm(pair[0, :2]-pair[1, :2]) < 1.95:
                    continue
                new_cov = cov - min(1.65, .60*var[1])*np.outer(axes[:, 1], axes[:, 1])
                pair[:, 3] = .5*np.log(new_cov[0, 0])
                pair[:, 5] = new_cov[0, 1] / new_cov[0, 0]
                pair[:, 4] = .5*np.log(new_cov[1, 1] - pair[0, 5]*new_cov[0, 1])
                pair[:, 2] = np.log(np.clip(np.exp(spot[2])*.83, .27, .65))
                proposals.append(np.vstack((np.delete(p, [i, j], axis=0), pair)))
        improved = False
        for candidate in sorted(proposals, key=lambda v: fit.merit(v, 4.))[:3]:
            fit.bias = original_bias
            alternative = fit.fit(candidate, 8, 3., model=_FIXED_JACOBIAN)
            score = fit.merit(alternative, 3.)
            if score < base - 1.:
                p, base, improved = alternative, score, True
        fit.bias = original_bias
        if not improved:
            break
    return p


def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    """Estimate the first-interval cell impulses from the three exposures."""
    with threadpool_limits(limits=1, user_api='blas'):
        replay = _Replay(n, dt, rx, ry, blur, u, w)
        x, y = np.tile(np.arange(n)+.5, n), np.repeat(np.arange(n)+.5, n)
        plane = np.kron(np.eye(3), np.column_stack((np.ones(n*n), x/n-.5, y/n-.5)))
        deviations = frames.reshape(3*n*n, -1) - replay.baseline
        q = np.zeros_like(deviations[:n*n])
        # Search for contacts at several scales and orientations.
        shapes = [[np.log(width), np.log(width), 0.] for width in (.72, 1.18, 1.72)]
        for angle in np.arange(4) * (np.pi/4):
            c, s = np.cos(angle), np.sin(angle)
            major, minor = 1.57**2, .81**2
            xx = major*c*c + minor*s*s
            xy = (major-minor)*c*s
            yy = major*s*s + minor*c*c
            shapes.append([.5*np.log(xx), .5*np.log(yy-xy*xy/xx), xy/xx])
        shapes = np.array(shapes)
        dx, dy = x[:, None]-x, y[:, None]-y
        kernels = []
        for logx, logy, shear in shapes:
            distance = (dx*np.exp(-logx))**2 + ((dy-shear*dx)*np.exp(-logy))**2
            kernels.append(np.exp(-.5*distance))
        templates = np.asfortranarray(np.hstack(kernels), dtype=np.float32)
        responses = replay.linear @ templates / noise
        for col, data in enumerate(deviations.T):
            if not np.any(np.isfinite(data) & (np.abs(data) > noise)):
                continue
            fit = _Fit(replay, col, data, plane, noise, x, y)
            bank = responses[fit.good]
            bank -= fit.plane @ solve(fit.gram, fit.plane.T @ bank, assume_a='pos')
            bank = np.asfortranarray(bank, dtype=np.float32)
            norm2 = (bank*bank).sum(axis=0)
            p = np.empty((0, 6))
            for k in range(sites):
                model = _FIXED_JACOBIAN if k >= 1 else _LINEAR
                p = _append(fit, p, bank, norm2, shapes, model)
                p = fit.fit(p, 5, 3., model=model)
            p = _repair(fit, p, bank, norm2, shapes)
            p = fit.fit(p, 7, 2.5, model=_PHYSICAL)
            p = fit.fit(p, 8, None, model=_PHYSICAL)
            q[:, col] = _refine_footprints(fit, p)
        return q

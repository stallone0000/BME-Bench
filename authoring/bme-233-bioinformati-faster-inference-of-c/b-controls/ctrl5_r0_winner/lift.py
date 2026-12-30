"""Reusable event representation."""

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


def _panels(ns):
    a, b = ns
    cells = np.indices((a + 1, b + 1)).reshape(2, -1).T[1:-1] / ns
    young = [(0, 0), (.5, 0), (0, .5), (.9, .25), (.25, .9)]
    old = [(0, 0), (.5, 0), (0, .5), (1, 0), (0, 1)]

    def weights(centers):
        distances = cells[None] - np.asarray(centers)[:, None]
        return np.sqrt(.01 + np.exp(-24 * np.sum(distances**2, axis=2)))

    return weights(young), weights(old)


def _dual(frame):
    return np.linalg.solve(frame.T @ frame, frame.T)


def _project(target, left, right, tangent):
    """Return the weighted residual and the factors used in its differential."""
    a, b = _dual(left), _dual(right)
    row = a @ target
    col = target @ b.T
    core = a @ col
    if tangent:
        # (I - P_left) target (I - P_right), with weighted frames.
        row = row - core @ right.T
        residual = target - left @ row - col @ right.T
    else:
        residual = target - (left @ core) @ right.T
    return residual, (a, b, row, col, core)


def _gradient(target, left, right, factors, error_gradient, tangent):
    """Differentiate the residual through the two orthogonal projectors."""
    a, b, row, col, core = factors
    # For a frame W with dual A, the projector differential is
    # (I - W A) dW A plus its transpose.
    if tangent:
        ga = error_gradient.T @ a.T
        gb = error_gradient @ b.T
        grad_left = error_gradient @ row.T + target @ (ga - right @ (b @ ga))
        grad_right = error_gradient.T @ (col - left @ core) + target.T @ (gb - left @ (a @ gb))
    else:
        ga = error_gradient @ right
        gb = error_gradient.T @ left
        grad_left = ga @ core.T + col @ (ga.T @ a.T)
        grad_right = gb @ core + row.T @ (gb.T @ b.T)
    return left @ (a @ grad_left) - grad_left, right @ (b @ grad_right) - grad_right


class _Fit:
    def __init__(self, transfer, branch, young, old, rank):
        self.d, self.rank = len(branch[0]), rank
        self.young, self.old = young[:, :, None], old[:, :, None]
        weights = self.young * self.old.transpose(0, 2, 1)
        target = transfer * weights
        norm = np.linalg.norm(target.reshape(5, -1), axis=1) / self.d
        self.target = target / norm[:, None, None]
        amplitude = branch[0] * branch[1:] / (branch[0]**2 + (.1 * branch[0].mean())**2)
        background = amplitude[:, :, None] * transfer[0] * weights[1:]
        contrast = np.linalg.norm((target[1:] - background).reshape(4, -1), axis=1) / self.d
        self.relative = (norm[1:] / contrast)[:, None, None]
        self.background = -(amplitude[:, :, None] * (weights[1:] / weights[0])
                            * (norm[0] / contrast)[:, None, None])
        self.best_score = np.inf
        self.best = None

    def objective(self, frames, power):
        u, v = frames.reshape(2, self.d, self.rank)
        left, right = self.young * u, self.old * v
        projections = [
            _project(x, l, r, c > 0)
            for c, (x, l, r) in enumerate(zip(self.target, left, right))
        ]
        residual = np.array([p[0] for p in projections])
        adjusted = self.relative * residual[1:] + self.background * residual[0]
        peak = max(np.max(np.abs(residual)), np.max(np.abs(adjusted)))
        if peak < self.best_score:
            self.best_score = peak
            self.best = frames.copy()

        # Increasing the p-norm power approaches the largest cell error.
        # Scaling by the peak keeps powers bounded during the line search.
        raw = residual / peak
        relative = adjusted / peak
        raw_power = raw * np.abs(raw)**(power - 2)
        relative_power = relative * np.abs(relative)**(power - 2)
        total = np.sum(raw * raw_power) + np.sum(relative * relative_power)
        loss = total**(1 / power)
        raw_power[0] += np.sum(self.background * relative_power, axis=0)
        raw_power[1:] += self.relative * relative_power
        du, dv = np.zeros_like(u), np.zeros_like(v)
        for c, (x, l, r) in enumerate(zip(self.target, left, right)):
            gl, gr = _gradient(x, l, r, projections[c][1], raw_power[c], c > 0)
            du += self.young[c] * gl
            dv += self.old[c] * gr
        return peak * loss, np.stack((du, dv)).ravel() * (loss / total)

    def run(self, frames, stages):
        for power, steps in stages:
            if self.best_score <= .40:
                break
            frames = np.concatenate([np.linalg.qr(frame)[0].ravel() for frame in frames])
            result = minimize(self.objective, frames, args=(power,), method="L-BFGS-B",
                              jac=True, options={"maxiter": steps, "ftol": 1e-11,
                                                 "gtol": 1e-7, "maxcor": 15})
            frames = result.x.reshape(2, self.d, self.rank)


def pack(transfer, branch, ns, rank):
    """Fit shared frames, then calibrate each channel in its weighted panel."""
    young, old = _panels(ns)
    with threadpool_limits(limits=1, user_api="blas"):
        fit = _Fit(transfer, branch, young, old, rank)
        value = fit.target[0]
        u, _, vt = np.linalg.svd(value, full_matrices=False)
        frames = (u[:, :rank] / young[0, :, None], vt[:rank].T / old[0, :, None])
        fit.run(frames, [(8, 100), (16, 150), (32, 220), (64, 260), (128, 320)])
        restart_stages = [(8, 150), (16, 200), (32, 260), (64, 300), (128, 320)]
        if fit.best_score > .50:
            # The value SVD can concentrate on a few cells. Also seed the fit
            # from the derivative panels, mapping their axes to the value panel.
            left_targets = fit.target * (fit.young[0] / fit.young)
            right_targets = fit.target * (fit.old[0] / fit.old).transpose(0, 2, 1)
            left_gram = value @ value.T + .2 * np.sum(
                left_targets[1:] @ left_targets[1:].transpose(0, 2, 1), axis=0
            )
            right_gram = value.T @ value + .2 * np.sum(
                right_targets[1:].transpose(0, 2, 1) @ right_targets[1:], axis=0
            )
            seed = (np.linalg.eigh(left_gram)[1][:, -rank:] / fit.young[0],
                    np.linalg.eigh(right_gram)[1][:, -rank:] / fit.old[0])
            fit.run(seed, restart_stages)

        if fit.best_score > .54:
            rng = np.random.default_rng(2026)
            for spread in (.25, .65, 1.5):
                best = fit.best.reshape(2, fit.d, rank)
                seed = np.array([np.linalg.qr(frame)[0] for frame in best])
                seed += (spread / np.sqrt(fit.d)) * rng.standard_normal(seed.shape)
                fit.run(seed, restart_stages)
                if fit.best_score <= .53:
                    break

        if fit.best_score > .55:
            fit.run(fit.best.reshape(2, fit.d, rank), [(256, 400)])

        u, v = [np.linalg.qr(frame)[0] for frame in fit.best.reshape(2, fit.d, rank)]
        core = np.empty((5, rank, rank))
        left_motion = np.empty((4, fit.d, rank))
        right_motion = np.empty_like(left_motion)
        for c, (dy, ex) in enumerate(zip(young, old)):
            left, right = dy[:, None] * u, ex[:, None] * v
            target = dy[:, None] * transfer[c] * ex
            a, b = _dual(left), _dual(right)
            col, row = target @ b.T, target.T @ a.T
            core[c] = a @ col
            if c:
                left_motion[c - 1] = (col - left @ core[c]) / dy[:, None]
                right_motion[c - 1] = (row - right @ core[c].T) / ex[:, None]
        cu, singular, cvt = np.linalg.svd(core[0], full_matrices=False)
        floor = 1.000001e-8
        if singular[-1] < floor:
            # The correction has spectral norm at most the floor, so its
            # weighted cell errors stay below the calibration tolerance.
            core[0] += (cu * np.maximum(floor - singular, 0.)) @ cvt
    return u, v, core, left_motion, right_motion

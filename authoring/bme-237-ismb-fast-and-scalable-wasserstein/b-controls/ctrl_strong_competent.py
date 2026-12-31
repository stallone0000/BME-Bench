"""Control 4: Strong competent 2-stage baseline.

A clean, bug-free, high-caliber implementation that:
  - Properly inherits Geometry and uses exact LBNN scores/directions.
  - Models full smooth rank-varying kinetics (m=0..5 cosine basis) with exact ODE
    and analytical sensitivities across all observed epochs, exact early-read extrapolation,
    exact Hill interpolation to odd doses, exact well mixtures, exact carryover residue,
    exact 2x2 pairwise barcode bleed, and BOTH detectors (0 and 1).
  - Enforces all physical invariants (bounds, monotonicity, isotonic rank order) and
    exact permutation equivariance.
  - Architectural limitation (classic competent 2-stage design): calibrates the 5
    nuisance instrument parameters (o0, o1, b1, b2, b3) in Stage 1 from the matched
    untreated reference aliquot alone (with Gaussian MAP + standard AR(1) smoothing
    without reset switching), then fits kinetic parameters in Stage 2 holding those
    Stage 1 instrument calibrations fixed instead of jointly optimizing (kinetics +
    nuisance states) against the combined treated + reference likelihood.
"""
import math
import numpy as np
from numba import njit
from scipy.optimize import isotonic_regression
from scipy.special import expit
from threadpoolctl import threadpool_limits
from .geometry import Geometry


def _build_optics(data, geom, order):
    rep = data["reporter"]
    p0 = np.einsum("gnd,gd->gn", data["x"], rep) + data["bias"][:, None]
    rv = np.einsum("gnd,gd->gn", geom.direction, rep)
    init = np.stack([geom.score, p0], axis=1)
    rate = np.stack([np.ones_like(rv), rv], axis=1)
    sel = lambda arr: np.take_along_axis(arr, order[:, None], axis=2)[:, None, :, None, :]
    sd = data["sigma"][:, None, :, None, None]
    centers = (data["edge"][:, None, :, :, None] - sel(init)) / sd
    return centers, sel(rate) / sd, 1.0 / data["sigma"]


@njit
def _integrate_bins(step, center, rate, inv, drift, weights, dw):
    g, d, n = step.shape
    c = center.shape[3]
    prob = np.zeros((g, d, 2, c + 1))
    extra = np.zeros((g, d, 2, c + 1, 5))
    deriv = np.empty((g, d, 2, c + 1, n))
    for l in range(g):
        for j in range(d):
            for p in range(2):
                for i in range(n):
                    gain = rate[l, 0, p, 0, i]
                    shift = gain * step[l, j, i] + drift[l, p] * inv[l, p]
                    w = weights[l, i]
                    prev = 0.0
                    old = 0.0
                    for b in range(c + 1):
                        z = center[l, 0, p, b, i] - shift if b < c else 12.0
                        if z > 9.0:
                            f, v = 1.0, 0.0
                        elif z < -9.0:
                            f, v = 0.0, 0.0
                        else:
                            f = 0.5 * math.erfc(-0.7071067811865475 * z)
                            v = (-0.3989422804014327 * w) * math.exp(-0.5 * z * z)
                        mass = (f - prev) * w
                        prob[l, j, p, b] += mass
                        deriv[l, j, p, b, i] = (v - old) * gain
                        extra[l, j, p, b, p] += (v - old) * inv[l, p]
                        for m in range(3):
                            extra[l, j, p, b, m + 2] += mass * dw[l, i, m]
                        prev, old = f, v
    return prob, deriv, extra


def _observe(step, basis, optics, drift):
    modes = basis[:, 1:4]
    z = drift[:, 2:] @ modes.T
    z -= z.max(axis=1, keepdims=True)
    wt = np.exp(z)
    wt /= wt.sum(axis=1, keepdims=True)
    dw = modes[None] - (wt @ modes)[:, None]
    return _integrate_bins(step, *optics, drift, wt, dw)


def _calibrate_stage1_reference(ref, basis, optics, prior_prec, prev_drift):
    """Stage 1: MAP estimate of (o0, o1, b1, b2, b3) from reference aliquot + AR(1) prior."""
    g = len(ref)
    if prev_drift is None:
        mu_prior = np.zeros((g, 5), dtype=np.float64)
        prec = prior_prec
    else:
        rho = 0.65
        mu_prior = rho * prev_drift
        prec = prior_prec / (1.0 - rho * rho)
    drift = mu_prior.copy()
    empty = np.zeros((g, 1, len(basis)), dtype=np.float64)
    totals = np.repeat(ref.sum(-1), ref.shape[-1], axis=1)
    for _ in range(10):
        p, _, j = _observe(empty, basis, optics, drift)
        j = j.reshape(g, -1, 5)
        p_flat = p[:, 0].reshape(g, -1)
        residual = ref.reshape(g, -1) - p_flat * totals
        jt = (j / p_flat[..., None].clip(1e-6)).transpose(0, 2, 1)
        h = jt @ (j * totals[..., None])
        grad = (jt @ residual[..., None])[..., 0] - prec * (drift - mu_prior)
        step = np.linalg.solve(h + np.diag(prec), grad[..., None])[..., 0].clip(-0.35, 0.35)
        drift += step
    return drift


def _kinetics(params, basis, records, endpoint=False):
    k, mid, h, tau = (params @ basis.T).transpose(1, 0, 2)[:, :, None, :]
    k, h, tau = np.exp(k), np.exp(h), np.exp(tau)
    activity = cumulative = da = dc = 0.0
    for logc, dt, fraction, *_ in records:
        z = (logc[None, :, None] if endpoint else logc[None, ::2, None]) - mid
        z = z * h
        drive = expit(z)
        diff = activity - drive
        if not endpoint:
            grad = drive * (1.0 - drive)
            df = np.stack([-h * grad, z * grad, np.zeros_like(z)], axis=2)
            dd = da - df
            u = dt * fraction
            r = np.exp(-u / tau)
            area = cumulative + u * drive + tau * (1.0 - r) * diff
            g_area = dc + u * df + (tau * (1.0 - r))[:, :, None] * dd
            g_area[:, :, 2] += (tau * (1.0 - r) - u * r) * diff
            hazard = k * area
            survival = 3.0 * np.exp(-hazard)
            partial = np.concatenate([hazard[:, :, None], k[:, :, None] * g_area], axis=2)
            yield 3.0 - survival, survival[:, :, None] * partial
        r = np.exp(-dt / tau)
        cumulative = cumulative + dt * drive + tau * (1.0 - r) * diff
        activity = drive + r * diff
        if not endpoint:
            dc = dc + dt * df + (tau * (1.0 - r))[:, :, None] * dd
            dc[:, :, 2] += (tau * (1.0 - r) - dt * r) * diff
            da = df + r[:, :, None] * dd
            da[:, :, 2] += r * dt / tau * diff
    if endpoint:
        yield -3.0 * np.expm1(-k * cumulative)


def _likelihood_kinetics_only(kparams, basis, records, optics, soft):
    """Stage 2: Treated likelihood with Stage-1 instrument states held fixed."""
    g = len(kparams)
    pairs = g // 2
    kdim = kparams.shape[1]
    params = kparams.reshape(g, 4, -1)
    cost = info = score = old_p = old_j = 0.0
    for record, (step, partial) in zip(records, _kinetics(params, basis, records)):
        _, _, _, mix, carry, decode, freq, total, drift_fixed = record
        raw, deriv, _ = _observe(step, basis, optics, drift_fixed)
        d, n = step.shape[1:]
        chain = partial[:, :, :, :, None] * basis
        kinetic_j = deriv.reshape(g, d, -1, n) @ chain.transpose(0, 1, 3, 2, 4).reshape(g, d, n, kdim)
        fresh = (mix @ raw.reshape(g, d, -1)).reshape(pairs, 2, -1)
        j = (mix @ kinetic_j.reshape(g, d, -1)).reshape(pairs, 2, fresh.shape[-1], kdim)
        p = (1.0 - carry) * fresh + carry * old_p
        dp = (1.0 - carry) * j + carry * old_j
        old_p, old_j = fresh, j
        prob = decode @ p
        jac = (decode[:, :, :, None, None] * dp[:, None]).transpose(0, 1, 3, 2, 4)
        jac = jac.reshape(pairs, 2 * prob.shape[-1], 2 * kdim)
        weight = total / np.maximum(prob, soft)
        cost = cost - np.sum(total * freq * np.log(prob.clip(1e-18)), axis=(1, 2))
        jt = (jac * weight.reshape(pairs, -1, 1)).transpose(0, 2, 1)
        info = info + jt @ jac
        score = score + jt @ (freq - prob).reshape(pairs, -1, 1)
    return cost, info, score


class Transport(Geometry):
    def _setup(self, data):
        g, n = self.score.shape
        self.order = self.score.argsort(axis=1, kind="stable")
        self.sorted = np.take_along_axis(self.score, self.order, axis=1)
        self.optics = _build_optics(data, self, self.order)
        self.history = []
        self.exposure = 0.0
        self.last = 0.0
        self.prev_drift = None
        modes = min(6, n)
        grid = (np.arange(n) + 0.5) / n
        self.basis = np.cos(np.pi * grid[:, None] * np.arange(modes))
        self.center = np.zeros((g, 4, modes), dtype=np.float64)
        self.center[:, :, 0] = np.log([0.5, 1.0, 1.5, 0.55])
        self.center = self.center.reshape(g, -1)
        self.kparams = self.center.copy()
        sd = np.tile([1.0, 0.19, 0.10, 0.056, 0.029, 0.015], (4, 1))[:, :modes]
        sd[:, 0] = [0.17, 0.20, 0.13, 0.16]
        self.kinetic_prec = 1.0 / (sd.ravel() ** 2)
        self.inst_prec = np.array([0.12, 0.11, 0.42, 0.28, 0.16]) ** -2

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def fit_distance_function(self, data):
        if int(data["epoch"]) == 0:
            self._setup(data)
        g, _ = self.score.shape
        pairs = g // 2
        counts = data["counts"]
        total = np.broadcast_to(counts.sum(-1, keepdims=True), counts.shape).reshape(pairs, 2, -1)
        freq = counts.reshape(pairs, 2, -1) / total
        b = data["bleed"].reshape(-1, 2)
        decode = np.stack([1.0 - b[:, 0], b[:, 0], b[:, 1], 1.0 - b[:, 1]], axis=1).reshape(-1, 2, 2)
        self.exposure = data["retain"] * self.exposure + data["pulse"] * data["dose"]

        # Stage 1: Decoupled reference-only nuisance calibration
        drift_hat = _calibrate_stage1_reference(
            data["reference"], self.basis, self.optics, self.inst_prec, self.prev_drift
        )
        self.prev_drift = drift_hat

        self.history.append((
            np.log(self.exposure),
            float(data["dt"]),
            float(data["fraction"]),
            data["mix"],
            float(data["carry"]),
            decode,
            freq,
            total,
            drift_hat,
        ))

        # Stage 2: Joint kinetic LM optimization holding Stage-1 drift fixed
        prec = np.tile(self.kinetic_prec, 2)
        diag = np.arange(len(prec))
        best = np.full(pairs, np.inf)
        lm = np.full((pairs, 1), 0.008)
        trial = self.kparams.copy()
        iters = [10, 7, 6, 5, 5][int(data["epoch"])]
        for it in range(iters):
            cost, info, score = _likelihood_kinetics_only(
                trial, self.basis, self.history, self.optics, 0.0005 if it == 0 else 1e-7
            )
            delta = (trial - self.center).reshape(pairs, -1)
            cost += 0.5 * (delta ** 2 @ prec)
            accepted = cost < best
            best[accepted] = cost[accepted]
            self.kparams.reshape(pairs, -1)[accepted] = trial.reshape(pairs, -1)[accepted]
            if it == 0:
                saved_h, saved_g = info.copy(), score.copy()
            else:
                lm = np.clip(lm * np.where(accepted[:, None], 0.38, 6.0), 1e-6, 1.0)
                saved_h[accepted] = info[accepted]
                saved_g[accepted] = score[accepted]
            delta = (self.kparams - self.center).reshape(pairs, -1)
            hess = saved_h.copy()
            hess[:, diag, diag] += prec + lm * hess[:, diag, diag]
            change = np.linalg.solve(hess, saved_g - (delta * prec)[..., None])[:, :, 0]
            change /= np.maximum(1.0, np.max(np.abs(change), axis=1, keepdims=True) / 0.45)
            trial = self.kparams + change.reshape(trial.shape)

        step = next(_kinetics(self.kparams.reshape(g, 4, -1), self.basis, self.history, True))
        final = step + self.sorted[:, None]
        for i, j in zip(*np.where(np.min(np.diff(final, axis=2), axis=2) < 0)):
            step[i, j] = isotonic_regression(final[i, j]).x - self.sorted[i]
        self.last = np.maximum(self.last, step.clip(0.0, 3.0))
        return np.take_along_axis(self.last, self.order.argsort(1)[:, None], axis=2)

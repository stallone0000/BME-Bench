#!/bin/bash
set -eu
cd /workspace
cat > survival.py <<'PY'
"""Adapted survival loss and site integration points."""

import numpy as np
import torch
from numba import njit
from scipy.linalg import block_diag
from threadpoolctl import threadpool_limits


class CoxLoss(torch.nn.Module):
    def __init__(self):
        super(CoxLoss, self).__init__()

    @staticmethod
    def get_R_matrix(survival_time):
        return survival_time[None, :] >= survival_time[:, None]

    def neg_par_log_likelihood(self, pred, labels):
        """
        Calculate the average Cox negative partial log-likelihood
        Input:
            pred: linear predictors from trained model.
            survival_time: survival time from ground truth
            survival_event: survival event from ground truth: 1 for event and 0 for censored
        Output:
            cost: the survival cost to be minimized
        """
        survival_time = labels[:, 1]
        survival_event = labels[:, 0].reshape((-1, 1))
        pred = pred.reshape((-1, 1))
        n_observed = torch.sum(survival_event)
        R_matrix = self.get_R_matrix(survival_time)
        R_matrix = R_matrix.to(pred)

        risk_set_sum = R_matrix.mm(torch.exp(pred))
        diff = pred - torch.log(risk_set_sum)
        sum_diff_in_observed = torch.transpose(diff, 0, 1).mm(survival_event)
        loss = (-(sum_diff_in_observed) / n_observed).reshape((-1,))
        return loss

    def forward(self, y_pred, labels, **_):
        """
        Compute the loss.
        Parameters
        ----------
        y_pred : torch.Tensor
        labels : torch.Tensor
        Returns
        -------
        loss : torch.Tensor
            Loss value.
        """
        loss = self.neg_par_log_likelihood(y_pred, labels)
        return loss

    def calibrate(self, score, labels):
        """Return a positive slope and the three baseline cumulative hazards."""
        from scipy.optimize import brentq

        t = labels[:, 1].astype(int)
        e = labels[:, 0]
        count = np.bincount(t, e)

        def at_risk(v):
            return np.bincount(t, v)[::-1].cumsum()[::-1]

        def gradient(b):
            w = np.exp(b * score)
            return count @ (at_risk(score * w) / at_risk(w)) - e @ score

        b = (
            0.25
            if np.ptp(score) == 0 or gradient(0.25) >= 0
            else 2.0 if gradient(2.0) <= 0 else brentq(gradient, 0.25, 2.0)
        )
        increments = count / at_risk(np.exp(b * score))
        return b, np.array([increments[: k + 1].sum() for k in (12, 36, 60)])


def biology(c):
    # Robust probabilistic PCA. Refit after replacing only gross deviations,
    # then estimate the isotropic component from the residual degrees of freedom.
    z = c.copy()
    for iteration in range(12):
        mu = z.mean(0)
        eig, q = np.linalg.eigh(np.cov(z.T))
        keep = eig > 3.5 * np.median(eig)
        u = q[:, keep]
        fit = mu + ((z - mu) @ u) @ u.T
        error = c - fit
        scale = 1.4826 * np.median(abs(error))
        radius = max(3 * scale, 1.5 * 0.6**iteration)
        z = (
            fit + np.clip(error, -radius, radius)
            if iteration < 9
            else np.where(abs(error) > 4 * scale, fit, c)
        )
    var = scale**2 * c.shape[1] / (~keep).sum()
    basis = u * np.sqrt(np.maximum(eig[keep] - var, 0))
    spikes = abs(error) > 6 * scale
    return mu, basis, var, (1 + spikes.sum()) / c.size


def affine(designs, target, group):
    coef = [
        np.linalg.lstsq(d[group], a[group], rcond=None)[0]
        for d, a in zip(designs, np.split(target, 3, axis=1))
    ]
    return np.concatenate([b[0] for b in coef]), block_diag(*[b[1:].T for b in coef])


def shared_fit(err, u, radius):
    # Two-dimensional weighted least squares with redescending cell weights.
    scores = err @ u
    products = np.column_stack((u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2))
    for width in (2 * radius, radius, radius):
        w = 1 / (1 + ((err - scores @ u.T) / width) ** 2) ** 2
        aa, ab, bb = (w @ products).T
        aa += 1e-6
        bb += 1e-6
        x, y = ((w * err) @ u).T
        scores = (
            np.column_stack((bb * x - ab * y, aa * y - ab * x))
            / (aa * bb - ab * ab)[:, None]
        )
    return scores @ u.T


def characterize(c, local, batch):
    def avg(x):
        return x.reshape(-1, 40, 48).mean(1)

    designs = [np.column_stack((np.ones(len(c)), a)) for a in np.split(c, 3, 1)]
    zero = avg(local)
    gain = np.sqrt(avg((local - zero[batch]) ** 2))
    gain /= np.exp(np.log(gain).mean(0))
    y = (local - zero[batch]) / gain[batch]
    b, a = affine(designs, y, slice(None))
    residual = (y - b - c @ a.T).clip(-2, 2)
    interaction = np.column_stack((residual, residual * c.clip(-3, 3)))
    starts = []
    # Compete additive and slope-sensitive projections under a robust
    # mixture-of-regressions criterion, before estimating technical covariance.
    for features in (residual, interaction):
        scores = features @ np.linalg.eigh(features.T @ features)[1][:, -3:]
        for col in scores.T:
            route = col > np.median(col)
            for _ in range(4):
                losses = []
                for label in (False, True):
                    b, a = affine(designs, y, route == label)
                    losses.append(np.log1p((y - b - c @ a.T) ** 2).sum(1))
                route = losses[1] < losses[0]
            starts.append((np.minimum(*losses).mean(), route))
    route = min(starts, key=lambda pair: pair[0])[1]
    tech = np.zeros_like(c)
    clean = y
    for iteration in range(22):
        predictions, costs, models = [], [], []
        radius = max(3.5 * scale, 1.2 * 0.69**iteration) if iteration else 1.5
        for label in (False, True):
            g = route == label
            offset, mat = affine(designs, clean - tech, g)
            expected = c @ mat.T + offset
            residual = clean[g] - expected[g]
            eig, vec = np.linalg.eigh(residual.T @ residual / len(residual))
            u = vec[:, -2:]
            shared = shared_fit(y - expected, u, radius)
            err = y - expected - shared
            costs.append(np.log1p((err / radius) ** 2).sum(1))
            predictions.append(expected + shared)
            if label:
                second = shared
            else:
                first = shared
            latent = u * np.sqrt(np.maximum(eig[-2:] - np.median(eig), 0))
            models.append((offset, mat, latent))
        route = costs[1] < costs[0]
        tech = np.where(route[:, None], second, first)
        pred = np.where(route[:, None], predictions[1], predictions[0])
        err = y - pred
        scale = 1.4826 * np.median(abs(err))
        w = 1 / (1 + ((y - pred) / radius) ** 4)
        mass = avg(w)
        means = avg(w * pred) / mass
        center = avg(w * local) / mass
        xx = pred - means[batch]
        gain = (avg(w * local * xx) / avg(w * xx**2)).clip(0.1, 10)
        zero = center - gain * means
        # Exact channel-wise affine reparameterization, including latent loadings.
        gm = np.exp(np.log(gain).mean(0))
        gain /= gm
        beta = (zero / gain).mean(0)
        zero -= gain * beta
        pred = gm * pred + beta
        tech *= gm
        y = (local - zero[batch]) / gain[batch]
        err = y - pred
        clean = pred + np.where(abs(err) <= radius, err, 0.0)
    fitted = []
    for label, (offset, mat, latent) in enumerate(models):
        r = err[route == label]
        sd = np.median(abs(r), axis=0) * 1.4826
        noise = (0.8 * sd**2 + 0.2 * scale**2) * 1.25
        fitted.append(
            (gm * offset + beta, gm[:, None] * mat, gm[:, None] * latent, noise)
        )
    return zero, gain, fitted


def pilot(x, mu, basis, var, model):
    # Simultaneous sparse regression in both measurement spaces. The
    # preliminary posterior scores also supply unlabeled population moments.
    offset, mat, tech, noise = model
    design = np.column_stack((mat @ basis, tech))
    variance = noise + var * (mat**2).sum(1)
    w = np.isfinite(x).astype(float)
    y = np.nan_to_num(x - offset - mu @ mat.T)
    masked = (w / variance)[:, :, None] * design
    gram = design.T @ masked + np.eye(design.shape[1])
    solver = np.linalg.solve(gram, masked.transpose(0, 2, 1))
    dictionary = np.vstack((np.eye(48), mat.T))
    norms = np.linalg.norm(dictionary, axis=1)
    dictionary /= norms[:, None]
    step = 1 / np.linalg.norm(dictionary, 2) ** 2
    sigma = np.sqrt(np.mean(variance))
    coef = extrap = np.zeros((len(y), 96))
    for phase in range(2):
        penalty = (
            1.55 * sigma if not phase else 1.8 * sigma / (1 + (coef / (4 * sigma)) ** 4)
        )
        for k in range(11):
            a = y - extrap @ dictionary
            f = (solver @ a[..., None])[..., 0]
            err = w * (a - f @ design.T)
            nxt = extrap + step * err @ dictionary.T
            nxt = np.sign(nxt) * np.maximum(0, np.abs(nxt) - step * penalty)
            extrap = nxt + k / (k + 3) * (nxt - coef)
            coef = nxt
    order = np.argsort(-np.abs(coef), axis=1)[:, :12]
    selected = np.where(
        np.take_along_axis(np.abs(coef), order, axis=1) > 4 * sigma, order, -1
    )
    cost = (
        (err**2 / variance).sum(1)
        + (f**2).sum(1)
        + np.minimum(16, (coef / sigma) ** 2).sum(1)
    )
    return cost, f[:, : basis.shape[1]], selected


def adapt(pilots, mu, basis, var, batch):
    a, b = pilots
    route = a[0] > b[0]
    scores = np.where(route[:, None], b[1], a[1])
    center = np.median(scores.reshape(20, 128, -1), axis=1)
    # Shrink sparse-batch estimates and noisy covariance towards panel moments.
    center = 0.85 * center + 0.15 * scores.mean(0)
    means = mu + center @ basis.T
    covs = []
    for rows in (slice(None, 1024), slice(1024, None)):
        f = (scores[rows] - center[batch[rows]]).clip(-4, 4)
        cov = 0.75 * np.cov(f.T) + 0.25 * np.eye(basis.shape[1])
        covs.append(basis @ cov @ basis.T + var * np.eye(48))
    prob = (route.reshape(20, 128).sum(1) + 2) / 132
    return means, covs, prob


@njit
def pursuit(values, proj, dictionary, norm, cross, initial, penalties):
    """Conditional model selection with rank-one precision updates.

    Each selected direction has a diffuse Gaussian amplitude. Compare the
    integrated squared-error improvement less log determinant and prior odds.
    """
    n, width = values.shape
    out = np.empty_like(values)
    costs = np.empty(n)
    ridge = 0.16
    for i in range(n):
        p = proj[i]
        r = p @ values[i]
        selected = np.full(12, -1)
        occupied = np.zeros(3, np.int64)
        count = 0
        for sweep in range(4):
            if sweep > 1 and count < 2:
                break
            changed = False
            for slot in range(12):
                old = selected[slot]
                if old >= 0:
                    count -= 1
                    if old >= width:
                        occupied[(old - width) // 16] = 0
                    a = dictionary[old]
                    u = p @ a
                    d = ridge - np.dot(u, a)
                    r += u * (np.dot(a, r) / d)
                    norm[i] += (dictionary @ u) ** 2 / d
                    for j in range(width):
                        for k in range(width):
                            p[j, k] += (u[j] / d) * u[k]
                    selected[slot] = -1
                corr = dictionary @ r
                best = 0.0
                j = -1
                if sweep == 0:
                    j = initial[i, slot]
                    if j < 0 or norm[i, j] <= 2 * ridge:
                        break
                    if j >= width and occupied[(j - width) // 16]:
                        continue
                else:
                    for k in range(len(corr)):
                        d = norm[i, k]
                        if d <= 2 * ridge or (
                            k >= width and occupied[(k - width) // 16]
                        ):
                            continue
                        gain = corr[k] ** 2 / d - penalties[k // width]
                        if gain > best:
                            gain -= np.log(d / ridge)
                            if gain > best:
                                best = gain
                                j = k
                if old != j:
                    changed = True
                if j < 0:
                    if not np.any(selected[slot + 1 :] >= 0):
                        break
                    continue
                selected[slot] = j
                count += 1
                if j >= width:
                    occupied[(j - width) // 16] = 1
                u = p @ dictionary[j]
                d = norm[i, j]
                r -= u * (corr[j] / d)
                norm[i] -= (dictionary @ u) ** 2 / d
                for k in range(width):
                    for l in range(width):
                        p[k, l] -= (u[k] / d) * u[l]
            if sweep and not changed:
                break
        sparse = np.zeros(width)
        cost = np.dot(r, values[i])
        for j in selected:
            if j >= 0:
                cost += penalties[j // width] + np.log(ridge / norm[i, j])
            if j >= width:
                sparse[j - width] = np.dot(dictionary[j], r) / ridge
        costs[i] = cost
        out[i] = cross @ r + sparse
    return costs, out


def decode(x, batch, model, pilot_fit, means, covs, prior, focal_rate, plausible, preferred):
    offset, mat, tech, noise = model
    dictionary = np.ascontiguousarray(np.vstack((np.eye(48), mat.T)))
    mean = means[batch]
    values = np.nan_to_num(x - offset - mean @ mat.T)
    w = np.isfinite(x).astype(float)
    costs = np.full(len(x), np.inf)
    result = np.zeros_like(x)
    initial = pilot_fit[2]
    events = initial[preferred]
    fault_rate = ((events >= 0) & (events < 48)).sum() / max(w[preferred].sum(), 1)
    rates = np.array([fault_rate, focal_rate]).clip(0.0001, 0.25)
    penalties = 2 * np.log((1 - rates) / rates)
    # The two classes are scored separately. Partially pool log odds when
    # focal evidence is scarce, keeping the more frequent fault prior intact.
    if penalties[1] > penalties[0]:
        penalties[1] = (2 * penalties[1] + penalties[0]) / 3
    diag = np.arange(48)
    for start, stop, cov in ((0, 1024, covs[0]), (1024, len(x), covs[1])):
        cross = np.ascontiguousarray(cov @ mat.T)
        base = mat @ cross + tech @ tech.T + np.diag(noise)
        rows = np.flatnonzero(plausible[start:stop]) + start
        for lo in range(0, len(rows), 256):
            sl = rows[lo : lo + 256]
            masked = base * w[sl, :, None] * w[sl, None, :]
            masked[:, diag, diag] += 1 - w[sl]
            p = np.linalg.inv(masked)
            logdet = np.linalg.slogdet(masked)[1]
            p[:, diag, diag] *= w[sl]
            norm = np.column_stack((p[:, diag, diag], ((p @ mat) * mat).sum(1))) + 0.16
            costs[sl], result[sl] = pursuit(
                values[sl], p, dictionary, norm, cross, initial[sl], penalties
            )
            costs[sl] += logdet
    return costs - 2 * np.log(prior[batch]), result + mean


def restore_joint(central, local, x):
    if np.array_equal(central, local):
        return x.clip(-12, 12)
    with threadpool_limits(1, user_api="blas"):
        c, l, v = [a.reshape(len(a), 48) for a in (central, local, x)]
        mu, basis, var, rate = biology(c)
        zero, gain, models = characterize(c, l, np.arange(len(c)) // 40)
        batch = np.arange(len(x)) // 128
        corrected = (v - zero[batch]) / gain[batch]
        pilots = [pilot(corrected, mu, basis, var, m) for m in models]
        means, covs, prob = adapt(pilots, mu, basis, var, batch)
        # Only discard a route when the sparse screening fit is decisive.
        best = np.minimum(pilots[0][0], pilots[1][0])
        cutoff = 1.8 * best + 60
        (e0, y0), (e1, y1) = [
            decode(corrected, batch, m, p, means, covs, pr, rate, p[0] <= cutoff, p[0] == best)
            for m, p, pr in zip(models, pilots, (1 - prob, prob))
        ]
        y = np.where((e0 < e1)[:, None], y0, y1)
        return np.where(np.isnan(x), np.nan, y.reshape(x.shape).clip(-12, 12))
PY

cat > survival.py <<'PY'
"""Measurement transfer and site calibration for the frozen survival service."""
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits


class CoxLoss(torch.nn.Module):
    @staticmethod
    def get_R_matrix(survival_time):
        return survival_time[None, :] >= survival_time[:, None]

    def neg_par_log_likelihood(self, pred, labels):
        pred = pred.reshape(-1)
        times = labels[:, 1]
        deaths = labels[:, 0] == 1
        risk = self.get_R_matrix(times[deaths]) if bool(deaths.all()) else (
            times[None, :] >= times[deaths, None]
        )
        totals = torch.logsumexp(pred[None, :].masked_fill(~risk, -torch.inf), dim=1)
        return (totals - pred[deaths]).mean().reshape(1)

    def forward(self, y_pred, labels, **_):
        return self.neg_par_log_likelihood(y_pred, labels)

    def calibrate(self, score, labels):
        """Fit a bounded slope and the Breslow cumulative baseline hazard."""
        month = labels[:, 1].astype(np.intp)
        deaths = np.bincount(month, weights=labels[:, 0], minlength=73)
        event_month = np.flatnonzero(deaths)
        count = deaths[event_month]
        shift = np.max(score)
        centered = score - shift
        event_sum = labels[:, 0] @ centered

        def suffix(weights):
            return np.bincount(month, weights=weights, minlength=len(deaths))[
                ::-1
            ].cumsum()[::-1][event_month]

        def gradient(slope):
            weights = np.exp(slope * centered)
            return count @ (suffix(weights * centered) / suffix(weights)) - event_sum

        if np.ptp(score) == 0 or gradient(0.25) >= 0:
            slope = 0.25
        elif gradient(2.0) <= 0:
            slope = 2.0
        else:
            slope = brentq(gradient, 0.25, 2.0, xtol=1e-12)
        jumps = count * np.exp(-slope * shift) / suffix(np.exp(slope * centered))
        hazard = (event_month[None, :] <= np.array([12, 36, 60])[:, None]) @ jumps
        return float(slope), hazard


def _mad(values):
    return 1.4826 * np.median(np.abs(values - np.median(values, axis=0)), axis=0)


def _design(central):
    """Give each local coordinate its own within-stream affine regression."""
    n, streams, width = central.shape
    design = np.broadcast_to(
        np.concatenate([np.ones((n, streams, 1)), central], axis=2)[:, :, None, :],
        (n, streams, width, width + 1),
    ).reshape(n, streams * width, width + 1).transpose(1, 0, 2).copy()
    identity = np.tile(np.column_stack([np.zeros(width), np.eye(width)]), (streams, 1))
    return design, identity


def _regression(design, target, weight, identity, penalty=0.22):
    weighted = design.transpose(0, 2, 1) * weight.T[:, None, :]
    gram = weighted @ design
    ridge = np.full(design.shape[-1], penalty)
    ridge[0] = 0.0001
    gram += np.diag(ridge)
    rhs = (weighted @ target.T[..., None])[..., 0] + ridge * identity
    return np.linalg.solve(gram, rhs[..., None])[..., 0]


def _predict(design, coefficient):
    return (design @ coefficient[..., None])[..., 0].T


def _panel_starts(design, identity, local):
    coefficient = identity
    for _ in range(6):
        residual = local - _predict(design, coefficient)
        scale = np.maximum(_mad(residual), 0.02)
        weight = 1 / np.sqrt(1 + (residual / (2 * scale)) ** 2)
        coefficient = _regression(design, local, weight, identity)
    residual = local - _predict(design, coefficient)
    scale = np.maximum(_mad(residual), 0.02)
    features = np.clip(residual / scale, -3, 3)
    features -= features.mean(axis=0)
    central = design[::identity.shape[1] - 1, :, 1:].transpose(1, 0, 2)
    central = central.reshape(len(local), -1)
    left, singular, _ = np.linalg.svd(central - central.mean(axis=0), full_matrices=False)
    factors = left[:, :5] * np.sqrt(len(local))
    augmented = np.concatenate([features, (features[:, None] * factors[..., None]).reshape(len(local), -1)], axis=1)
    axes, _, _ = np.linalg.svd(augmented, full_matrices=False)
    main, _, _ = np.linalg.svd(features, full_matrices=False)
    seeds = np.column_stack((main[:, :4], axes[:, :5], features[:, :3]))
    candidates = []
    fit_scale = np.maximum(0.48 * scale, 0.022)
    for seed in seeds.T:
        membership = (seed > np.median(seed)).astype(float)
        for _ in range(13):
            fits = []
            costs = []
            for share in (membership, 1 - membership):
                weight = share[:, None]
                if fits or _:
                    previous = previous_fits[len(fits)] if _ else coefficient
                else:
                    previous = coefficient
                error = (local - _predict(design, previous)) / fit_scale
                estimate = _regression(design, local, weight * (4 / (4 + error**2)), identity)
                error = (local - _predict(design, estimate)) / fit_scale
                cost = 2 * np.log1p(error**2 / 4).sum(axis=1)
                fits.append(estimate)
                costs.append(cost)
            previous_fits = fits
            prior = np.clip(membership.mean(), 0.04, 0.96)
            membership = expit(costs[1] - costs[0] + np.log(prior / (1 - prior)))
        criterion = np.logaddexp(np.log(prior) - costs[0], np.log1p(-prior) - costs[1]).sum()
        candidates.append((criterion, fits, membership))
    candidates.sort(key=lambda item: item[0], reverse=True)
    distinct = []
    for _, fits, membership in candidates:
        if all(min(np.mean(abs(membership - other)), np.mean(abs(1 - membership - other))) > 0.09
               for _, other in distinct):
            distinct.append((fits, membership))
        if len(distinct) == 3:
            break
    return distinct


def _gaussian_posterior(residual, precision, loading, prior_precision):
    weighted = loading.T[None, :, :] * precision[:, None, :]
    information = prior_precision + weighted @ loading
    covariance = np.linalg.inv(information)
    mean = (covariance @ (weighted @ residual[..., None]))[..., 0]
    uncertainty = np.sum((covariance @ loading.T) * loading.T, axis=1)
    return mean, covariance, uncertainty, information


def _mixture(residual, variance, broad, rate):
    good = np.log1p(-rate) - 0.5 * (np.log(variance) + residual**2 / variance)
    bad = np.log(rate) - 0.5 * (np.log(broad) + residual**2 / broad)
    return expit(good - bad), np.logaddexp(good, bad)


def _noise_start(residual, share):
    active = share > 0.5
    scale = np.maximum(_mad(residual[active]), 0.012)
    clipped = np.clip(residual / scale, -3.5, 3.5)
    empirical = (clipped.T * share) @ clipped / share.sum()
    eigenvalue, eigenvector = np.linalg.eigh(empirical)
    floor = max(np.median(eigenvalue), 0.08)
    rank = min(5, np.count_nonzero(eigenvalue > 2.9 * floor))
    loading = eigenvector[:, -rank:] * np.sqrt(np.maximum(eigenvalue[-rank:] - floor, 0)) if rank else eigenvector[:, :0]
    loading *= scale[:, None]
    variance = np.maximum((np.diag(empirical) * scale**2 - (loading**2).sum(axis=1)) * 0.65, 0.012**2)
    return loading, variance


def _fit_panel(design, identity, local, models, membership):
    """Fit the version maps and the technical covariance on paired profiles."""
    fits = []
    for coefficient, share in zip(models, (membership, 1 - membership)):
        loading, variance = _noise_start(local - _predict(design, coefficient), share)
        fits.append((coefficient, loading, variance, 0.08, 9.0))
    for _ in range(16):
        updated = []
        evidences = []
        for (coefficient, loading, variance, rate, broad), share in zip(fits, (membership, 1 - membership)):
            residual = local - _predict(design, coefficient)
            adjusted = residual
            unit = np.eye(loading.shape[1])
            for step in range(5):
                good, _ = _mixture(adjusted, variance * (1.5 if step == 0 else 1), broad, rate)
                precision = good / variance + (1 - good) / broad
                factor, covariance, uncertainty, information = _gaussian_posterior(residual, precision, loading, unit)
                adjusted = residual - factor @ loading.T
            # One expected-data update of the regression and technical loadings.
            precision *= share[:, None]
            coefficient = _regression(design, local - factor @ loading.T, precision * variance, identity)
            residual = local - _predict(design, coefficient)
            moment = covariance + factor[:, :, None] * factor[:, None, :]
            gram = np.einsum('nd,nij->dij', precision, moment) + unit * 0.01
            rhs = (precision * residual).T @ factor
            loading = np.linalg.solve(gram, rhs[..., None])[..., 0]
            adjusted = residual - factor @ loading.T
            uncertainty = np.sum((covariance @ loading.T) * loading.T, axis=1)
            squares = adjusted**2 + uncertainty
            clean = share[:, None] * good
            bad = share[:, None] * (1 - good)
            variance = np.maximum((clean * squares).sum(axis=0) / np.maximum(clean.sum(axis=0), 1), 0.008**2)
            broad = max(0.4, (bad * squares).sum() / max(bad.sum(), 1))
            rate = np.clip(bad.sum() / (share.sum() * local.shape[1]), 0.007, 0.35)
            _, evidence = _mixture(adjusted, variance, broad, rate)
            evidence = evidence.sum(axis=1) - 0.5 * ((factor**2).sum(axis=1) + np.linalg.slogdet(information)[1])
            evidences.append(evidence)
            updated.append((coefficient, loading, variance, rate, broad))
        prior = np.clip(membership.mean(), 0.025, 0.975)
        first = np.log(prior) + evidences[0]
        second = np.log1p(-prior) + evidences[1]
        membership = expit(first - second)
        fits = updated
    return np.logaddexp(first, second).sum(), fits
PY

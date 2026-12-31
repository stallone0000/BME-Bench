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
        risk = times[None, :] >= times[deaths, None]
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
    left, _, _ = np.linalg.svd(central - central.mean(axis=0), full_matrices=False)
    factors = left[:, :5] * np.sqrt(len(local))
    augmented = np.concatenate([features, (features[:, None] * factors[..., None]).reshape(len(local), -1)], axis=1)
    axes, _, _ = np.linalg.svd(augmented, full_matrices=False)
    main, _, _ = np.linalg.svd(features, full_matrices=False)
    seeds = np.column_stack((main[:, :4], axes[:, :5], features[:, :3]))
    starts = [seed > np.median(seed) for seed in seeds.T]
    for seed in (main[:, 0], axes[:, 0], (features**2).sum(axis=1)):
        lower, upper = np.quantile(seed, [0.2, 0.8])
        starts.extend((seed < lower, seed > upper))
    candidates = []
    fit_scale = np.maximum(0.48 * scale, 0.022)
    for start in starts:
        membership = start.astype(float)
        previous_fits = [coefficient, coefficient]
        for _ in range(13):
            fits = []
            costs = []
            for share in (membership, 1 - membership):
                weight = share[:, None]
                previous = previous_fits[len(fits)]
                error = (local - _predict(design, previous)) / fit_scale
                estimate = _regression(design, local, weight * (4 / (4 + error**2)), identity)
                error = (local - _predict(design, estimate)) / fit_scale
                cost = 2 * np.log1p(error**2 / 4).sum(axis=1)
                fits.append(estimate)
                costs.append(cost)
            previous_fits = fits
            prior = np.clip(membership.mean(), 0.04, 0.96)
            membership = np.clip(expit(costs[1] - costs[0] + np.log(prior / (1 - prior))), 1e-8, 1 - 1e-8)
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
    sample = residual[active] if active.sum() >= 8 else residual
    scale = np.maximum(_mad(sample), 0.012)
    clipped = np.clip(residual / scale, -3.5, 3.5)
    empirical = (clipped.T * share) @ clipped / share.sum()
    eigenvalue, eigenvector = np.linalg.eigh(empirical)
    floor = max(np.median(eigenvalue), 0.08)
    rank = min(4, np.count_nonzero(eigenvalue > 4.5 * floor))
    split = len(eigenvalue) - rank
    loading = eigenvector[:, split:] * np.sqrt(np.maximum(eigenvalue[split:] - floor, 0))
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
        membership = np.clip(expit(first - second), 1e-8, 1 - 1e-8)
        fits = updated
    return np.logaddexp(first, second).sum(), fits


def _biology(central):
    """Separate the strong stream factors from coordinate-scale variation."""
    n, streams, width = central.shape
    blocks = []
    minor = np.zeros((streams * width, streams * width))
    for stream in range(streams):
        features = central[:, stream] - central[:, stream].mean(axis=0)
        eigenvalue, eigenvector = np.linalg.eigh(features.T @ features / n)
        if eigenvalue[-1] <= 1e-12:
            rank = 0
        else:
            ratios = eigenvalue[1:] / np.maximum(eigenvalue[:-1], eigenvalue[-1] * 1e-6)
            split = np.argmax(ratios)
            if ratios[split] > 4:
                rank = width - 1 - split
            else:
                noise_floor = np.median(eigenvalue[:width // 2])
                rank = np.count_nonzero(eigenvalue > 3 * noise_floor)
            rank = min(rank, width // 2)
        split = width - rank
        basis = eigenvector[:, split:] * np.sqrt(np.maximum(eigenvalue[split:], 1e-10))
        block = np.zeros((streams * width, rank))
        region = slice(stream * width, (stream + 1) * width)
        block[region] = basis
        blocks.append(block)
        small = (eigenvector[:, :split] * np.maximum(eigenvalue[:split], 0)) @ eigenvector[:, :split].T
        minor[region, region] = small
    return np.concatenate(blocks, axis=1), minor


def _patient_model(model, biology, minor, center):
    coefficient, technical, variance, rate, broad = model
    channels = len(center)
    width = coefficient.shape[1] - 1
    transform = np.zeros((channels, channels))
    for start in range(0, channels, width):
        region = slice(start, start + width)
        transform[region, region] = coefficient[region, 1:]
    offset = coefficient[:, 0] + transform @ center
    loading = np.column_stack((transform @ biology, technical))
    cross = minor @ transform.T
    local_minor = transform @ cross
    return offset, loading, cross, local_minor, variance, rate, broad


def _infer_patients(data, observed, model, prior, initial, start_mask=None):
    offset, loading, _, local_minor, noise, rate, broad = model
    mean, covariance = prior
    rank = len(mean)
    prior_precision = np.eye(loading.shape[1])
    prior_precision[:rank, :rank] = np.linalg.inv(covariance)
    residual = np.where(observed, data - offset - mean @ loading[:, :rank].T, 0)
    variance = noise + np.diag(local_minor)
    if initial is None:
        start_mask = observed if start_mask is None else start_mask
        adjusted = residual
        for expansion in (25, 12, 6, 3):
            soft = variance * expansion
            precision = start_mask / (soft * np.sqrt(1 + adjusted**2 / (4 * soft)))
            factor, _, _, _ = _gaussian_posterior(residual, precision, loading, prior_precision)
            adjusted = residual - factor @ loading.T
    else:
        shifted = initial.copy()
        shifted[:, :rank] -= mean
        adjusted = residual - shifted @ loading.T
    for expansion in ((2.5, 1.5, 1, 1, 1, 1, 1, 1) if initial is None else (1, 1, 1, 1, 1)):
        good, _ = _mixture(adjusted, variance * expansion, broad, rate)
        precision = observed * (good / (variance * expansion) + (1 - good) / (4 * broad))
        factor, posterior, uncertainty, information = _gaussian_posterior(residual, precision, loading, prior_precision)
        adjusted = residual - factor @ loading.T
    _, evidence = _mixture(adjusted, variance, broad, rate)
    penalty = ((factor @ prior_precision) * factor).sum(axis=1)
    volume = np.linalg.slogdet(information)[1] + np.linalg.slogdet(covariance)[1]
    evidence = (evidence * observed).sum(axis=1) - 0.5 * (penalty + volume)
    # Predict each cell using the other cells before estimating its fault probability.
    cavity = np.maximum(1 - precision * uncertainty, 0.015)
    predictive_variance = uncertainty / cavity
    good, _ = _mixture(adjusted / cavity, variance + predictive_variance, broad + predictive_variance, rate)
    factor[:, :rank] += mean
    return factor, posterior[:, :rank, :rank], evidence, good


def _reconstruct(data, observed, model, prior, good, biology, center):
    offset, loading, cross, local_minor, noise, rate, broad = model
    mean, covariance = prior
    rank = len(mean)
    technical = loading[:, rank:]
    biologic = loading[:, :rank]
    cov_factor_local = covariance @ biologic.T
    local_cov = local_minor + technical @ technical.T + biologic @ cov_factor_local
    central_cov = cross + biology @ cov_factor_local
    result = []
    for start in range(0, len(data), 256):
        batch = slice(start, start + 256)
        available = observed[batch]
        probability = good[batch]
        residual = np.where(available, data[batch] - offset - biologic @ mean, 0)
        system = local_cov * (available[:, None, :] & available[:, :, None])
        diagonal = np.arange(len(offset))
        base = system[:, diagonal, diagonal].copy()
        measurement = 1 / (probability / noise + (1 - probability) / (4 * broad))
        # Recheck faults with the full local covariance, then match each
        # clean/fault mixture's conditional mean with a Gaussian update.
        for _ in range(2):
            system[:, diagonal, diagonal] = base + measurement
            inverse = np.linalg.inv(system)
            update = (inverse @ residual[..., None])[..., 0]
            marginal = 1 / inverse[:, diagonal, diagonal]
            cavity_variance = np.maximum(marginal - measurement, 0)
            probability, _ = _mixture(update * marginal, noise + cavity_variance, broad + cavity_variance, rate)
            reliability = probability / (noise + cavity_variance) + (1 - probability) / (4 * broad + cavity_variance)
            measurement = 1 / reliability - cavity_variance
        system[:, diagonal, diagonal] = base + measurement
        update = np.linalg.solve(system, residual[..., None])[..., 0]
        result.append(center + biology @ mean + update @ central_cov.T)
    return np.concatenate(result)


def _transfer(central, local, x):
    panel = local.reshape(len(local), -1)
    design, identity = _design(central)
    candidates = _panel_starts(design, identity, panel)
    solutions = (_fit_panel(design, identity, panel, *candidate) for candidate in candidates)
    _, fitted = max(solutions, key=lambda result: result[0])
    biology, minor = _biology(central)
    center = central.reshape(len(central), -1).mean(axis=0)
    models = [_patient_model(model, biology, minor, center) for model in fitted]
    patient = x.reshape(len(x), -1)
    observed = np.isfinite(patient)
    result = np.empty_like(patient)
    rank = biology.shape[1]
    unit = np.eye(rank)
    # A separate factor distribution and version frequency can follow each cohort.
    cohorts = (slice(0, 1024), slice(1024, None)) if len(x) > 1024 else (slice(None),)
    for cohort in cohorts:
        data = patient[cohort]
        mask = observed[cohort]
        pattern = mask.reshape(len(data), *x.shape[1:]).any(axis=2) @ np.array([1, 2, 4])
        priors = [(np.zeros(rank), unit * 3) for _ in models]
        cohort_models = models.copy()
        initial = [None for _ in models]
        version = np.full((8, len(models)), 1 / len(models))
        for iteration in range(4):
            fit = [_infer_patients(data, mask, model, prior, seed)
                   for model, prior, seed in zip(cohort_models, priors, initial)]
            if iteration == 0:
                rng = np.random.default_rng(743)
                for drop in (0.18, 0.24, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50):
                    start_mask = mask & (rng.random(mask.shape) > drop)
                    for k, (model, prior) in enumerate(zip(cohort_models, priors)):
                        alternative = _infer_patients(data, mask, model, prior, None, start_mask)
                        better = alternative[2] > fit[k][2]
                        fit[k] = tuple(np.where(
                            better.reshape((-1,) + (1,) * (value.ndim - 1)), value, old
                        ) for value, old in zip(alternative, fit[k]))
            evidence = np.column_stack([entry[2] for entry in fit]) + np.log(version[pattern])
            probability = np.exp(evidence - logsumexp(evidence, axis=1, keepdims=True))
            if iteration == 3:
                break
            initial = [entry[0] for entry in fit]
            frequency = (probability.sum(axis=0) + 2) / (len(data) + 2 * len(models))
            counts = np.bincount(pattern, minlength=8)
            version = np.column_stack([
                (np.bincount(pattern, weights=share, minlength=8) + 32 * prevalence) / (counts + 32)
                for share, prevalence in zip(probability.T, frequency)
            ])
            updated = []
            for k, ((factor, posterior, _, good), share) in enumerate(zip(fit, probability.T)):
                offset, loading, cross, local_minor, noise, panel_rate, broad = models[k]
                available = mask * share[:, None]
                fault_rate = ((available * (1 - good)).sum() + 300 * panel_rate) / (available.sum() + 300)
                cohort_models[k] = (offset, loading, cross, local_minor, noise, np.clip(fault_rate, 0.007, 0.4), broad)
                factor = factor[:, :rank]
                count = share.sum() + 16
                mean = share @ factor / count
                centered = factor - mean
                covariance = ((centered.T * share) @ centered + np.einsum('n,nij->ij', share, posterior)
                              + 16 * (unit + np.outer(mean, mean))) / count
                updated.append((mean, covariance))
            priors = updated
        restored = [_reconstruct(data, mask, model, prior, entry[3], biology, center)
                    for model, prior, entry in zip(cohort_models, priors, fit)]
        result[cohort] = sum(values * share[:, None] for values, share in zip(restored, probability.T))
    return np.where(observed, np.clip(result, -12, 12), np.nan).reshape(x.shape)


def restore_joint(central, local, x):
    """Transfer observed descriptors to the central scale without changing support."""
    with threadpool_limits(limits=1, user_api='blas'):
        return _transfer(central, local, x)

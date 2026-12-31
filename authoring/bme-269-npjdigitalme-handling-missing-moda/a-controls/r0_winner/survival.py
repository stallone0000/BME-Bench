"""Adapted survival loss and site integration points."""
from contextlib import nullcontext

import numpy as np
import torch

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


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
        loss = (- (sum_diff_in_observed) / n_observed).reshape((-1,))
        return loss

    def forward(self, y_pred,  labels, **_):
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
        score = np.asarray(score, dtype=np.float64)
        event = labels[:, 0] == 1
        order = np.argsort(-labels[:, 1], kind="stable")
        times = labels[order, 1]
        death = event[order]
        # Every record in a tied month uses the risk set at the end of that month.
        ends = np.r_[np.flatnonzero(times[:-1] != times[1:]), len(times) - 1]
        risk = ends[np.searchsorted(ends, np.flatnonzero(death))]
        s = score[order] - score.max()

        def gradient(b):
            weight = np.exp(b * s)
            return np.sum(np.cumsum(weight * s)[risk] / np.cumsum(weight)[risk] - s[death])

        lo, hi = 0.25, 2.0
        if gradient(lo) >= 0.0:
            b = lo
        elif gradient(hi) <= 0.0:
            b = hi
        else:
            for _ in range(42):
                mid = (lo + hi) / 2
                if gradient(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            b = (lo + hi) / 2
        log_risk = np.logaddexp.accumulate(b * s)[risk] + b * score.max()
        increments = np.exp(np.clip(-log_risk, -700, np.log(20.0)))
        h = np.array([increments[times[death] <= month].sum() for month in (12, 36, 60)])
        return b, np.clip(h, np.finfo(float).tiny, 20.0)


def _covariance(values):
    centered = values - values.mean(axis=0)
    return centered.T @ centered / len(values)


def _posterior(residual, covariance, observed, rate, gross, iterations, initial=None):
    """Approximate conditioning under an independent two-scale error mixture.

    Each coordinate is updated against its Gaussian conditional distribution
    given the other coordinates. Its effective variance matches the resulting
    mixture's conditional mean. Unobserved coordinates contribute no likelihood.
    """
    d = covariance.shape[-1]
    diagonal = np.arange(d)
    masked = covariance * observed[:, :, None] * observed[:, None, :]
    masked[:, diagonal, diagonal] += ~observed
    extra = np.zeros_like(residual) if initial is None else initial.copy()
    log_odds = np.log(rate / (1 - rate))

    for step in range(iterations + 1):
        masked[:, diagonal, diagonal] += extra
        precision = np.linalg.inv(masked)
        masked[:, diagonal, diagonal] -= extra
        precision_diag = precision[:, diagonal, diagonal]
        projected = (precision @ residual[:, :, None])[:, :, 0]
        cavity = np.maximum(1 / precision_diag - extra, 1e-10)
        delta = projected / precision_diag
        broad = cavity + gross
        log_ratio = 0.5 * (np.log(cavity / broad) + delta**2 * (1 / cavity - 1 / broad))
        outlier = np.exp(-np.logaddexp(0, -(log_odds + log_ratio))) * observed
        if step < iterations:
            removed = outlier * gross / broad
            target = cavity * removed / np.maximum(1 - removed, 1e-12)
            extra = 0.35 * extra + 0.65 * target

    # Correct the Gaussian likelihood using the mixture likelihood of each
    # coordinate under the conditional distribution used in its update.
    gaussian = -0.5 * ((projected * residual).sum(1) - np.linalg.slogdet(precision)[1])
    adjustment = np.logaddexp(np.log1p(-rate), np.log(rate) + log_ratio)
    adjustment += 0.5 * (np.log1p(extra / cavity) - delta**2 * (1 / cavity - precision_diag))
    evidence = gaussian + (adjustment * observed).sum(1)
    gross_square = (gross * delta / broad)**2 + gross * cavity / broad
    ambiguity = outlier * (1 - outlier) * (gross * delta / broad)**2
    sensitivity = ambiguity / (cavity * precision_diag)**2
    return precision, projected, evidence, outlier, gross_square, sensitivity, extra


def _sparse_posterior(residual, covariance, observed, rate, gross, initial):
    """Marginalize exact Gaussian likelihoods near a likely corruption mask."""
    n, d = residual.shape
    rows = np.arange(n)
    diag = np.arange(d)
    log_prior = np.log(rate / (1 - rate))
    base = covariance * observed[:, :, None] * observed[:, None, :]
    base[:, diag, diag] += ~observed
    mask = initial.copy()

    def evaluate():
        matrix = base.copy()
        matrix[:, diag, diag] += gross * mask
        precision = np.linalg.inv(matrix)
        projected = (precision @ residual[:, :, None])[:, :, 0]
        flip = np.where(mask, -gross, gross)
        odds = np.where(mask, -log_prior, log_prior)
        denom = 1 + flip * precision[:, diag, diag]
        coeff = flip * projected / denom
        gain = 0.5 * (projected * coeff - np.log(denom)) + odds
        return precision, projected, flip, odds, denom, coeff, np.where(observed, gain, -np.inf)

    # Refine the initial mask by exact single-cell likelihood comparisons.
    for _ in range(d):
        *_, gain = evaluate()
        index = gain.argmax(axis=1)
        changed = gain[rows, index] > 1e-6
        if not changed.any():
            break
        mask[rows[changed], index[changed]] ^= True

    precision, projected, flip, odds, denom, coeff, gain = evaluate()
    a, b = np.triu_indices(d, k=1)
    entry = precision[:, a, b]
    interaction = flip[:, a] * flip[:, b] * entry
    determinant = denom[:, a] * denom[:, b] - interaction * entry
    first = (flip[:, a] * denom[:, b] * projected[:, a]
             - interaction * projected[:, b]) / determinant
    second = (flip[:, b] * denom[:, a] * projected[:, b]
              - interaction * projected[:, a]) / determinant
    pair_gain = 0.5 * (first * projected[:, a] + second * projected[:, b] - np.log(determinant))
    pair_gain += odds[:, a] + odds[:, b]
    pair_gain = np.where(observed[:, a] & observed[:, b], pair_gain, -np.inf)
    normalizer = np.logaddexp.reduce(np.column_stack((np.zeros(n), gain, pair_gain)), axis=1)
    pair_weight = np.exp(pair_gain - normalizer[:, None])
    update = coeff * np.exp(gain - normalizer[:, None])
    first *= pair_weight
    second *= pair_weight
    for j in range(d):
        update[:, j] += first[:, a == j].sum(axis=1) + second[:, b == j].sum(axis=1)
    mean_projection = projected - (precision @ update[:, :, None])[:, :, 0]
    evidence = 0.5 * (np.linalg.slogdet(precision)[1] - (projected * residual).sum(1))
    evidence += (mask * log_prior + observed * np.log1p(-rate)).sum(1) + normalizer
    return mean_projection, evidence


def _conditional_moments(covariance, observed, posterior):
    precision, projected, _, _, _, sensitivity, _ = posterior
    cross = covariance * observed[:, None, :]
    gain = cross @ precision
    mean = (cross @ projected[:, :, None])[:, :, 0]
    variance = covariance - gain @ cross.transpose(0, 2, 1)
    variance += (gain * sensitivity[:, None, :]) @ gain.transpose(0, 2, 1)
    return mean, variance


def _responsibilities(log_likelihood):
    likelihood = np.logaddexp.reduce(log_likelihood, axis=0)
    return np.exp(log_likelihood - likelihood), likelihood.sum()


def _fit_noise(residual, start, rate, gross, iterations, regression=None):
    """Fit a small Gaussian mixture to paired residuals with cell contamination."""
    n, d = residual.shape
    observed = np.ones_like(residual, dtype=bool)
    pooled = start[0][2]
    components = start
    identity = np.eye(d)
    if regression is not None:
        predictors, gains = regression
        pred = predictors - predictors.mean(axis=0)
        design = pred.T @ pred

    extra = [None] * len(components)
    for step in range(iterations + 1):
        means, variances, likelihoods, outliers, gross_squares = [], [], [], [], []
        for k, (weight, center, cov) in enumerate(components):
            posterior = _posterior(residual - center, cov, observed, rate, gross,
                                   6 if step < 5 else 3, extra[k])
            extra[k] = posterior[-1]
            mean, variance = _conditional_moments(cov, observed, posterior)
            means.append(center + mean)
            variances.append(variance)
            likelihoods.append(np.log(weight) + posterior[2])
            outliers.append(posterior[3])
            gross_squares.append(posterior[4])
        weights, likelihood = _responsibilities(np.array(likelihoods))
        if step == iterations:
            break

        counts = weights.sum(axis=1)
        new_components = []
        for k, (w, count, mean, var) in enumerate(zip(weights, counts, means, variances)):
            weight = (count + 3) / (n + 3 * len(counts))
            if count < 1e-8:
                new_components.append((weight, *components[k][1:]))
                continue
            center = np.average(mean, axis=0, weights=w)
            deviation = mean - center
            cov = (deviation.T @ (w[:, None] * deviation) + np.einsum("n,nij->ij", w, var))
            prior = 10 if len(components) > 1 else 1
            cov = (cov + prior * pooled) / (count + prior) + 1e-7 * identity
            new_components.append((weight, center, cov))
        components = new_components
        probs = np.array(outliers) * weights[:, :, None]
        outlier_counts = probs.sum(axis=(0, 1))
        average_rate = (outlier_counts.sum() + 0.7) / (n * d + 40)
        rate = np.clip((outlier_counts + 100 * average_rate) / (n + 100), 0.0005, 0.35)
        gross = np.clip((np.sum(probs * gross_squares) + 2 * gross) / (outlier_counts.sum() + 2),
                        0.1, 400)
        if regression is not None:
            clean = np.sum(weights[:, :, None] * np.array(means), axis=0)
            cov = np.linalg.inv(components[0][2])
            normal = design * cov
            # Pool information across coordinates to separate gain from a
            # specimen-wide shift even when these shifts dominate raw errors.
            penalty = np.maximum(np.diag(normal) * 0.025, 1e-8)
            gradient = np.sum(pred * ((clean - clean.mean(axis=0)) @ cov), axis=0)
            change = np.linalg.solve(normal + np.diag(penalty), gradient - penalty * (gains - 1))
            change = np.clip(gains + change, 0.05, 5.0) - gains
            gains += change
            residual = residual - predictors * change

    return components, rate, gross, likelihood


def _learn_panel(central, local):
    d = central.shape[1]
    residual = local - central
    center = np.median(residual, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(residual - center), axis=0), 1e-4)
    clipped = center + np.clip(residual - center, -3 * spread, 3 * spread)
    covariance = _covariance(clipped) + np.diag(0.025 * spread**2 + 1e-7)
    gross = np.clip(16 * np.median(spread**2), 0.3, 100)
    rate = np.full(d, 0.04)
    gains = np.ones(d)
    single, rate, gross, likelihood = _fit_noise(
        residual, [(1.0, center, covariance)], rate, gross, 19, (central, gains),
    )
    residual = local - central * gains
    _, center, covariance = single[0]
    observed = np.ones_like(residual, dtype=bool)
    projected = _posterior(residual - center, covariance, observed, rate, gross, 10)
    expected, _ = _conditional_moments(covariance, observed, projected)
    # Test splits by the size and direction of the paired residual. The
    # likelihood penalty keeps a single component for homogeneous panels.
    eigval, eigvec = np.linalg.eigh(covariance)
    whitened = (expected @ eigvec) / np.sqrt(eigval)
    structured = whitened[:, eigval >= max(2.5 * np.median(eigval), eigval[-1] * 0.12)]
    if structured.shape[1]:
        # Prefer a direction with skew or a flattened peak over a split
        # through the center of an approximately Gaussian direction.
        skew = np.abs((structured**3).mean(axis=0))
        flattening = np.maximum(3 - (structured**4).mean(axis=0), 0)
        split_axis = structured[:, np.argmax(skew + flattening)]
    else:
        split_axis = whitened[:, -1]
    candidates = [np.sum(whitened**2, axis=1), split_axis]
    best = (single, rate, gross)
    penalty = 0.33 * (1 + d + d * (d + 1) / 2) * np.log(len(central))
    criterion = likelihood
    for axis, quantile in zip(candidates, (0.72, 0.5)):
        cutoff = np.quantile(axis, quantile)
        groups = axis > cutoff
        if min(groups.sum(), (~groups).sum()) < 4:
            continue
        start = []
        for subset in (groups, ~groups):
            sample = expected[subset]
            group_cov = (len(sample) * _covariance(sample) + 18 * covariance) / (len(sample) + 18)
            start.append((subset.mean(), center + sample.mean(axis=0), group_cov))
        mixture, rates, width, fit = _fit_noise(residual, start, rate, gross, 12)
        if fit - penalty > criterion:
            criterion = fit - penalty
            best = mixture, rates, width
    return gains, *best


def _restore_cohort(x, center, covariance, gains, noise, rate, gross):
    observed = ~np.isnan(x)
    d = x.shape[1]
    n = len(x)
    if n == 0:
        return x.copy()
    measured = np.where(observed, x, 0.0)
    coverage = observed.sum(axis=0)
    # Work on the local gain scale until the final reconstruction.
    prior_mean = center * gains
    prior_cov = covariance * gains[:, None] * gains
    mean = prior_mean.copy()
    signal_cov = prior_cov.copy()
    prior_weights = np.array([part[0] for part in noise])
    mixture_weights = prior_weights.copy()
    original_rate = rate.copy()
    original_gross = gross

    # Allow structured artifacts to become more or less prominent in this
    # cohort. The lower eigenvalues anchor the ordinary measurement noise.
    decomposed = [np.linalg.eigh(part[2]) for part in noise]
    directions = [vec[:, val > 2.5 * np.median(val)] for val, vec in decomposed]
    scales = [val[val > 2.5 * np.median(val)] for val, _ in decomposed]
    artifact_covs = [part[2].copy() for part in noise]

    last_step = 13
    extra = [None] * len(noise)
    for step in range(last_step + 1):
        means, variances, likelihoods, posteriors = [], [], [], []
        for k, (weight, (_, offset, _), artifact_cov) in enumerate(
            zip(mixture_weights, noise, artifact_covs)
        ):
            residual = np.where(observed, measured - mean - offset, 0)
            local_cov = signal_cov + artifact_cov
            posterior = _posterior(residual, local_cov, observed, rate, gross,
                                   7 if step in (0, last_step) else 3, extra[k])
            extra[k] = posterior[-1]
            if step == last_step:
                projected, evidence = _sparse_posterior(
                    residual, local_cov, observed, rate, gross, posterior[3] > 0.5,
                )
                correction = (projected * observed) @ signal_cov
            else:
                correction, variance = _conditional_moments(signal_cov, observed, posterior)
                variances.append(variance)
                posteriors.append(posterior)
                evidence = posterior[2]
            means.append(mean + correction)
            likelihoods.append(np.log(weight) + evidence)
        weights, _ = _responsibilities(np.array(likelihoods))
        restored = np.sum(weights[:, :, None] * np.array(means), axis=0)
        if step == last_step:
            break

        mean = (restored.sum(axis=0) + 35 * prior_mean) / (n + 35)
        sums = 140 * prior_cov
        for w, conditional_mean, var in zip(weights, means, variances):
            dev = conditional_mean - mean
            sums += dev.T @ (w[:, None] * dev) + np.einsum("n,nij->ij", w, var)
        signal_cov = sums / (n + 140)
        counts = weights.sum(axis=1)
        mixture_weights = (counts + 65 * prior_weights) / (n + 65)
        outlier_weights = weights[:, :, None] * np.array([p[3] for p in posteriors])
        outlier_count = outlier_weights.sum(axis=(0, 1))
        gross_squares = np.array([p[4] for p in posteriors])
        gross = (np.sum(outlier_weights * gross_squares) + 90 * original_gross) / (
            outlier_count.sum() + 90
        )
        gross = np.clip(gross, max(0.1, original_gross / 4), min(400, original_gross * 4))
        overall = (outlier_count.sum() + 160 * original_rate.mean()) / (coverage.sum() + 160)
        rate = np.clip((outlier_count + 130 * original_rate + 90 * overall)
                       / (coverage + 220), 0.0005, 0.4)
        for k, (basis, eigenvalues) in enumerate(zip(directions, scales)):
            if not len(eigenvalues):
                continue
            artifact_mean, artifact_var = _conditional_moments(
                artifact_covs[k], observed, posteriors[k],
            )
            magnitude = ((artifact_mean @ basis)**2
                         + np.einsum("di,nde,ei->ni", basis, artifact_var, basis))
            multiplier = ((weights[k] @ magnitude / eigenvalues + 95) / (counts[k] + 95))
            change = np.clip(multiplier, 0.25, 5.0) - 1
            artifact_covs[k] = noise[k][2] + (basis * (eigenvalues * change)) @ basis.T

    return np.where(observed, np.clip(restored / gains, -12, 12), np.nan)


def restore(central, local, x):
    """Restore central-scale values while preserving the input's NaN mask."""
    result = np.full(x.shape, np.nan, dtype=np.float64)
    if not np.any(local != central):
        return np.clip(x, -12, 12)
    limit = threadpool_limits(limits=1, user_api="blas") if threadpool_limits else nullcontext()
    with limit:
        gains, noise, rate, gross = _learn_panel(central, local)
        center = central.mean(axis=0)
        covariance = _covariance(central) + 1e-6 * np.eye(central.shape[1])
        segments = (slice(0, 1024), slice(1024, None))
        for segment in segments:
            batch = x[segment]
            useful = np.flatnonzero((~np.isnan(batch)).any(axis=1))
            result[segment][useful] = _restore_cohort(
                batch[useful], center, covariance, gains, noise, rate, gross,
            )
    return result

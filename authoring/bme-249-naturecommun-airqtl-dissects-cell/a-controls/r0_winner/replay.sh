set -eu
sed -i '/^def prepare/,$d' kinship.py
cat >> kinship.py <<'PY'
import numpy as np
from scipy.interpolate import CubicSpline
from threadpoolctl import threadpool_limits


def _quality_basis(quality):
    knots = np.unique(np.quantile(quality, [0, .05, .25, .5, .75, .95, 1]))
    if knots.size < 2:
        return np.empty((quality.size, 0))
    spline = CubicSpline(knots, np.eye(knots.size), bc_type="natural")
    # Drop one column because the basis sums to an intercept.
    return spline(quality)[:, 1:]


def _locations(y, counts, quality):
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    groups = np.repeat(np.arange(counts.size), counts)
    basis = _quality_basis(quality)
    centered = basis - (np.add.reduceat(basis, starts, axis=0) / counts[:, None])[groups]
    fit = np.linalg.pinv(centered.T, rcond=1e-8)
    basis -= basis.mean(axis=0)
    leverage = np.sqrt(1.0 - 1.0 / counts[groups])
    locations = np.empty((len(y), len(counts)))
    noise = np.empty(len(y))

    for first in range(0, len(y), 128):
        batch = y[first:first + 128].astype(np.float64)
        means = np.add.reduceat(batch, starts, axis=1) / counts
        within = batch - means[:, groups]
        scale = np.maximum(np.median(np.abs(within / leverage), axis=1) / .67449, 1e-6)
        limit = 1.8 * scale[:, None]
        coef = np.clip(within, -limit, limit) @ fit
        for _ in range(4):
            adjusted = batch - coef @ basis.T
            loc = np.add.reduceat(adjusted, starts, axis=1) / counts
            # Initialize with the median for groups where outliers can be identified.
            for h, (start, count) in enumerate(zip(starts, counts)):
                if count >= 3:
                    loc[:, h] = np.median(adjusted[:, start:start + count], axis=1)
            for _ in range(4):
                res = adjusted - loc[:, groups]
                loc += np.add.reduceat(np.clip(res, -limit, limit), starts, axis=1) / counts
            res = adjusted - loc[:, groups]
            scale = np.maximum(np.median(np.abs(res / leverage), axis=1) / .67449, 1e-6)
            limit = 1.8 * scale[:, None]
            coef += np.clip(res, -limit, limit) @ fit if _ < 0 else 0
            # The centered design makes the update independent of group offsets.
            coef += np.clip(res, -limit, limit) @ fit
        locations[first:first + len(batch)] = loc
        noise[first:first + len(batch)] = scale ** 2
    return locations, noise


def _ancestry(dosage):
    genotype = dosage.astype(np.float64)
    genotype -= genotype.mean(axis=-1, keepdims=True)
    sd = np.sqrt(np.mean(genotype ** 2, axis=-1, keepdims=True))
    genotype /= np.maximum(sd, .3)
    flat = genotype.reshape(-1, genotype.shape[-1])
    eigenvalues, vectors = np.linalg.eigh(flat.T @ flat / len(flat))
    # Within-panel LD reduces the effective number of markers.
    ld = genotype @ genotype.transpose(0, 2, 1) / genotype.shape[-1]
    effective = (np.trace(ld, axis1=1, axis2=2).sum() ** 2
                 / max(np.sum(ld ** 2), 1e-12))
    bulk = max(np.mean(eigenvalues[:-4]), 1e-8)
    edge = bulk * (1 + np.sqrt(genotype.shape[-1] / max(effective, 1))) ** 2
    keep = np.flatnonzero(eigenvalues > 1.15 * edge)[-3:]
    return vectors[:, keep]


def _project(z, covariates):
    u, s, _ = np.linalg.svd(covariates, full_matrices=False)
    u = u[:, s > 1e-9 * s[0]]
    return z - (z @ u) @ u.T, u


def _pair_covariance(residual, counts, cell_noise, rank):
    donors = counts.size // 2
    # Normalization by within-group noise estimates the random-effect covariance
    # in the same units as the engine's independent cell noise.
    v0, v1 = np.split(residual / np.sqrt(cell_noise[:, None]), 2, axis=1)
    variance = np.array([np.mean(v0 ** 2, axis=1), np.mean(v1 ** 2, axis=1)])
    cross = np.mean(v0 * v1, axis=1)
    correction = counts.size / max(counts.size - rank, 1)
    diagonal = np.median(variance, axis=1) * correction - np.mean(
        (1 / counts).reshape(2, donors), axis=1
    )
    diagonal = np.maximum(diagonal, .025)
    offdiag = np.clip(np.median(cross) * correction,
                      -.95 * np.sqrt(diagonal.prod()), .95 * np.sqrt(diagonal.prod()))
    return np.array([[diagonal[0], offdiag], [offdiag, diagonal[1]]])


def prepare(y, dosage, counts, quality):
    with threadpool_limits(limits=2):
        return _prepare(y, dosage, counts, quality)


def _prepare(y, dosage, counts, quality):
    donors = counts.size // 2
    split = counts[:donors].sum()
    z0, noise0 = _locations(y[:, :split], counts[:donors], quality[:split])
    z1, noise1 = _locations(y[:, split:], counts[donors:], quality[split:])
    z = np.column_stack((z0, z1))
    noise = (noise0 + noise1) * .5
    noise = np.maximum(noise, max(np.median(noise) * .05, 1e-8))

    starts = np.r_[0, np.cumsum(counts)[:-1]]
    mean_quality = np.add.reduceat(quality, starts) / counts
    ancestry = _ancestry(dosage)
    state_covariates = []
    for depth, group_quality in zip(np.split(np.log(counts), 2), np.split(mean_quality, 2)):
        technical = np.column_stack((depth, group_quality))
        technical -= technical.mean(axis=0)
        technical /= np.maximum(np.linalg.norm(technical, axis=0), 1e-12)
        state_covariates.append(np.column_stack((technical, ancestry)))
    covariates = np.zeros((2 * donors, 2 * state_covariates[0].shape[1]))
    covariates[:donors, :state_covariates[0].shape[1]] = state_covariates[0]
    covariates[donors:, state_covariates[0].shape[1]:] = state_covariates[1]
    intercepts = np.repeat(np.eye(2), donors, axis=0)
    design = np.column_stack((intercepts, covariates))
    residual, base = _project(z, design)

    pair = _pair_covariance(residual, counts, noise, base.shape[1])
    covariance = np.kron(pair, np.eye(donors)) + np.diag(1 / counts)
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, residual.T).T
    whitened, _ = _project(whitened, np.linalg.solve(chol, base))
    # Correlation PCA limits the influence of high-variance genes on the programs.
    row_scale = np.sqrt(np.mean(whitened ** 2, axis=1))
    row_scale = np.maximum(row_scale, max(.3 * np.median(row_scale), 1e-8))
    singular, directions = np.linalg.svd(whitened / row_scale[:, None],
                                        full_matrices=False)[1:]
    dimensions = min(len(y), len(counts) - base.shape[1])
    spectrum = singular[:dimensions] ** 2
    # Compare with the noise edge, estimating bulk scale from the lower spectrum.
    rng = np.random.default_rng(21)
    reference = rng.standard_normal((len(y), len(counts) - base.shape[1]))
    reference /= np.sqrt(np.mean(reference ** 2, axis=1, keepdims=True))
    ref_spectrum = np.linalg.svd(reference, compute_uv=False) ** 2
    bulk = slice(dimensions // 3, 3 * dimensions // 4)
    scale = np.median(spectrum[bulk] / ref_spectrum[bulk])
    factors = min(20 - covariates.shape[1], np.count_nonzero(
        spectrum > 1.12 * scale * ref_spectrum[0]))
    if factors:
        programs = chol @ directions[:factors].T
        covariates = np.column_stack((covariates, programs))
        residual, base = _project(z, np.column_stack((intercepts, covariates)))

    pair = _pair_covariance(residual, counts, noise, base.shape[1])
    values, vectors = np.linalg.eigh(pair)
    pair = (vectors * np.clip(values, 2e-5, 49.99)) @ vectors.T
    k = np.kron(pair, np.eye(donors))
    c = np.zeros((len(counts), 20))
    c[:, :covariates.shape[1]] = covariates
    return np.clip(z, -100, 100), np.clip(c, -100, 100), k
PY
sed -i '/coef += np.clip(res, -limit, limit) @ fit if/d' kinship.py
sed -i 's/for _ in range(4):/for _ in range(4):/' kinship.py
sed -i '/^def infer/,$d' heritability.py
cat >> heritability.py <<'PY'
from itertools import combinations

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


def _model_statistics(gram, cross, energy, df):
    genes = len(energy)
    variants = gram.shape[1] // 2
    patterns = np.array([[1., 1.], [1., 0.], [0., 1.], [1., -1.]])
    contrasts = (patterns[:, :, None] * np.eye(variants)[None, :, :])
    contrasts = contrasts.transpose(2, 0, 1).reshape(4 * variants, -1)
    small_gram = (contrasts @ gram) @ contrasts.T
    small_cross = cross @ contrasts.T

    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    keep = eigenvalues > np.maximum(eigenvalues[:, -1:] * 1e-9, 1e-10)
    coordinates = (cross[:, None, :] @ eigenvectors)[:, 0, :]
    explained = np.sum(coordinates ** 2 / np.where(keep, eigenvalues, np.inf), axis=1)
    dof = np.maximum(df - keep.sum(axis=1), 1)
    rss = np.maximum(energy - explained, 0)
    typical = max(np.median(rss / dof), 1e-12)
    prior_df = 8.
    prior_ss = typical * prior_df
    reference = (rss + prior_ss) / (dof + prior_df)

    # A signed mixture encodes the observed scale of plausible additive effects.
    precision = reference / .125 ** 2
    center = .415
    scale = np.maximum(energy, 0) + prior_ss
    power = (float(df) + prior_df) * .5
    signs = np.array([1., -1.])
    pair_signs = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    singles = [(i,) for i in range(len(contrasts))]
    pairs = [(i, j) for i, j in combinations(range(len(contrasts)), 2) if i // 4 != j // 4]
    models = [()] + singles + pairs
    evidence = np.zeros((genes, len(models)))
    means = np.zeros((genes, len(models), 2))

    for index, model in enumerate(models[1:], 1):
        i = model[0]
        a = small_gram[:, i, i] + precision
        if len(model) == 1:
            score = small_cross[:, i, None] + (precision * center)[:, None] * signs
            mean = score / a[:, None]
            gain = score * mean - (precision * center ** 2)[:, None]
            determinant = a / precision
            states = mean[..., None]
        else:
            j = model[1]
            b = small_gram[:, j, j] + precision
            cov = small_gram[:, i, j]
            det = np.maximum(a * b - cov ** 2, precision ** 2)
            shift = (precision * center)[:, None] * pair_signs
            score_i = small_cross[:, i, None] + shift[:, [0, 0, 2, 2]]
            score_j = small_cross[:, j, None] + shift[:, [0, 1, 0, 1]]
            mean_i = (b[:, None] * score_i - cov[:, None] * score_j) / det[:, None]
            mean_j = (a[:, None] * score_j - cov[:, None] * score_i) / det[:, None]
            gain = score_i * mean_i + score_j * mean_j - (2 * precision * center ** 2)[:, None]
            determinant = det / precision ** 2
            states = np.stack((mean_i, mean_j), axis=-1)

        remaining = np.maximum(scale[:, None] - gain, prior_ss)
        log_likelihood = -power * np.log(remaining / scale[:, None])
        normalizer = logsumexp(log_likelihood, axis=1)
        evidence[:, index] = normalizer - np.log(states.shape[1]) - .5 * np.log(determinant)
        probabilities = np.exp(log_likelihood - normalizer[:, None])
        means[:, index, :len(model)] = (states * probabilities[..., None]).sum(axis=1)
    return contrasts, models, evidence, means


def _model_probabilities(models, evidence, variants):
    sizes = np.array([len(model) for model in models])
    type_counts = np.array([np.bincount([i % 4 for i in model], minlength=4)
                            for model in models], dtype=np.float64)
    # Learn sparse-model frequencies from the cohort with regularization for
    # small panels and exchangeable state labels.
    size_seed = 20 * np.array([.45, .4, .15])
    type_seed = 20 * np.array([.43, .22, .22, .13])
    size_prob = size_seed / size_seed.sum()
    type_prob = type_seed / type_seed.sum()
    opportunities = np.array([1, variants, variants * (variants - 1) // 2])
    size_membership = np.eye(3)[sizes]
    for iteration in range(16):
        log_prior = np.log(size_prob / opportunities)[sizes] + type_counts @ np.log(type_prob)
        weights = evidence + log_prior
        weights = np.exp(weights - logsumexp(weights, axis=1, keepdims=True))
        if iteration == 15:
            break
        totals = weights.sum(axis=0)
        size_update = size_seed + totals @ size_membership
        type_update = type_seed + totals @ type_counts
        type_update[1:3] = type_update[1:3].mean()
        size_prob = size_update / size_update.sum()
        type_prob = type_update / type_update.sum()
    return weights


def infer(gram, cross, energy, df):
    with threadpool_limits(limits=2):
        contrasts, models, evidence, means = _model_statistics(gram, cross, energy, df)
        variants = cross.shape[1] // 2
        weights = _model_probabilities(models, evidence, variants)
        coefficients = np.zeros((len(energy), len(contrasts)))
        for index, model in enumerate(models[1:], 1):
            coefficients[:, model] += weights[:, index, None] * means[:, index, :len(model)]
        effects = coefficients @ contrasts
        return np.clip(effects.reshape(-1, 2, variants), -1.5, 1.5)
PY

python3 - <<'PY'
from pathlib import Path
p=Path('heritability.py')
s=p.read_text().replace('contrasts = (patterns[:, :, None] * np.eye(variants)[None, :, :])\n    contrasts = contrasts.transpose(2, 0, 1).reshape(4 * variants, -1)','contrasts = (patterns[None, :, :, None] * np.eye(variants)[:, None, None, :])\n    contrasts = contrasts.reshape(4 * variants, -1)').replace('    pair_signs = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])','    pair_signs = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])').replace('shift = (precision * center)[:, None] * pair_signs\n            score_i = small_cross[:, i, None] + shift[:, [0, 0, 2, 2]]\n            score_j = small_cross[:, j, None] + shift[:, [0, 1, 0, 1]]','shift = (precision * center)[:, None]\n            score_i = small_cross[:, i, None] + shift * pair_signs[:, 0]\n            score_j = small_cross[:, j, None] + shift * pair_signs[:, 1]')
p.write_text(s)
p=Path('kinship.py')
s=p.read_text().replace('for _ in range(4):\n            adjusted', 'for iteration in range(4):\n            adjusted').replace('            coef += np.clip(res, -limit, limit) @ fit','            if iteration < 3:\n                coef += np.clip(res, -limit, limit) @ fit')
p.write_text(s)
PY

python3 - <<'PY'
from pathlib import Path
p=Path('kinship.py')
s=p.read_text().replace('    knots = np.unique(np.quantile(quality, [0, .05, .25, .5, .75, .95, 1]))','    knots = np.quantile(quality, [0, .05, .25, .5, .75, .95, 1])\n    knots = knots[np.r_[True, np.diff(knots) > 1e-10 * np.ptp(knots)]]')
s=s.replace('    donors = counts.size // 2\n    split = counts[:donors].sum()', '    donors = counts.size // 2\n    quality = quality / max(np.max(np.abs(quality)), np.finfo(np.float64).tiny)\n    split = counts[:donors].sum()').replace('singular, directions = np.linalg.svd(whitened / row_scale[:, None],\n                                        full_matrices=False)[1:]', '_, singular, directions = np.linalg.svd(whitened / row_scale[:, None],\n                                            full_matrices=False)').replace('        programs = chol @ directions[:factors].T\n        covariates', '        programs = chol @ directions[:factors].T\n        programs /= np.linalg.norm(programs, axis=0)\n        covariates')
p.write_text(s)
PY

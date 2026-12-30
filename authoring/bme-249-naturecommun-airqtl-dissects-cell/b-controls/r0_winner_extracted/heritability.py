def prod(p1, dar, dbr, mdiag):
	"""Product of two matrices A,B using pre-computed values.
	But not containing sigma (variance) multiplier.
	p1: 	A^T*B
	dar,
	dbr:	A^T*Q1^T, B^T*Q1^T
	mdiag:	Diagonal matrix to be put in the middle
	"""
	import numpy as np
	ans = p1 - np.matmul(dar, (mdiag * dbr).T)
	return ans

# --- extension ---
from itertools import combinations

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


def _model_statistics(gram, cross, energy, df):
    genes = len(energy)
    variants = gram.shape[1] // 2
    patterns = np.array([[1., 1.], [1., 0.], [0., 1.], [1., -1.]])
    contrasts = (patterns[None, :, :, None] * np.eye(variants)[:, None, None, :])
    contrasts = contrasts.reshape(4 * variants, -1)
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
            shift = (precision * center)[:, None]
            score_i = small_cross[:, i, None] + shift * pair_signs[:, 0]
            score_j = small_cross[:, j, None] + shift * pair_signs[:, 1]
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

"""Subject and matched-cohort functional connectivity."""
import numpy as np
from threadpoolctl import threadpool_limits
from torch import nn


def correlation(covariance):
    scale = np.sqrt(np.diag(covariance))
    normalization = scale[:, None] * scale[None, :]
    result = np.divide(
        covariance, normalization, out=np.zeros_like(covariance), where=normalization > 0
    )
    result = (result + result.T) * 0.5
    np.fill_diagonal(result, 1.0)
    return result


def subject_correlation(mean, deviations):
    """Average the Pearson matrices of antithetic draws of the fitted run."""
    parcels = mean.shape[1]
    center = mean - mean.mean(axis=0)
    deviations = deviations - deviations.mean(axis=1, keepdims=True)
    result = np.zeros((parcels, parcels))
    for sign in (1.0, -1.0):
        samples = center + sign * deviations
        norms = np.linalg.norm(samples, axis=1, keepdims=True)
        np.divide(samples, norms, out=samples, where=norms > 0)
        samples = samples.reshape(-1, parcels)
        result += samples.T @ samples
    result /= 2 * len(deviations)
    np.fill_diagonal(result, 1.0)
    return result


class generator(nn.Module):
    def forward(self, individual, scan, series, context):
        basis = scan["basis"]
        patterns, fitted, deviations = context
        subject = []
        cohort = []
        step = len(series) // 5
        windows = [slice(i, i + step) for i in range(0, len(series), step)]
        with threadpool_limits(limits=2, user_api="blas"):
            for section in (slice(None), *windows):
                subject.append(subject_correlation(fitted[section], deviations[:, section]))
                profiles = basis[section]
                centered = profiles - profiles.mean(axis=0)
                energy = np.sum(centered ** 2, axis=0)
                covariance = np.einsum("l,lij->ij", energy, patterns)
                cohort.append(correlation(covariance))
        return np.stack(subject), np.stack(cohort)

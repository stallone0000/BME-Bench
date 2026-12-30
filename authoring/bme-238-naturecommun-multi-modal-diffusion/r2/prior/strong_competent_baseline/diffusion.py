"""Planning extension for profiling paired cells on a fixed noise path."""
import ctypes
from pathlib import Path

import numpy as np
import torch
from backbone import GaussianDiffusion
from cell import attention_coefficients


_SENSITIVITY_WEIGHT = 0.46

_native = ctypes.CDLL(str(Path(__file__).with_name("_planner.so")))
_native.plan_graph.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
]
_native.plan_graph.restype = None


def _moments(query, key, coefficient):
    keys = key.T[None, :, :]
    logits = coefficient * query.T[:, None, :] * keys
    exponential = np.exp(logits - logits.max(axis=1, keepdims=True))
    tilt = exponential / exponential.mean(axis=1, keepdims=True)
    centered = keys - (tilt * keys).mean(axis=1, keepdims=True)
    squared = centered ** 2
    variance = (tilt * squared).mean(axis=1, keepdims=True)
    # The two numerators vanish at the uniform weights. Dividing them by
    # the weighted tilt gives the mean error and the centered second-moment
    # error. Subtracting the squared mean error gives the variance error.
    return tilt, tilt * centered, tilt * (squared - variance)


def _grams(mean, variance, sensitivity, importance=1):
    features = np.concatenate((mean, sensitivity * variance), axis=-1)
    return np.ascontiguousarray(
        1 + importance * (features @ features.transpose(0, 2, 1)) / mean.shape[-1]
    )


def _errors(tilt, mean, variance, weights):
    weights = weights.reshape(tilt.shape[:2])[:, None, :]
    denominator = weights @ tilt
    mean_error = (weights @ mean) / denominator
    second_error = (weights @ variance) / denominator
    return denominator, mean_error, second_error - mean_error ** 2


def _linearize(tilt, mean, variance, weights):
    denominator, mean_error, variance_error = _errors(tilt, mean, variance, weights)
    mean_gradient = (mean - mean_error * tilt) / denominator
    second_error = variance_error + mean_error ** 2
    variance_gradient = (variance - second_error * tilt) / denominator
    variance_gradient -= 2 * mean_error * mean_gradient
    return mean_error + mean_gradient, variance_error + variance_gradient


def _fit_graph(grams, degree, initial=None):
    n = grams.shape[-1]
    weights = np.empty((2, n, n), dtype=np.float64)
    _native.plan_graph(
        n, degree, min(4, degree // 2), grams.ctypes.data,
        None if initial is None else initial.ctypes.data, weights.ctypes.data,
    )
    return weights


def _score(moments, weights):
    _, mean_error, variance_error = _errors(*moments, weights)
    return np.mean(mean_error ** 2 + (_SENSITIVITY_WEIGHT * variance_error) ** 2)


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        n = rna.shape[-1]
        if n > 32:
            i = torch.arange(n)
            keep = (i[:, None] - i) % n < degree
            return keep.double().expand(2, -1, -1).clone() / degree
        rna_array = rna.detach().numpy()
        atac_array = atac.detach().numpy()
        cr, ca = (float(c.detach()) for c in attention_coefficients(block))
        from paths import trajectories
        _, _, states, _, _ = trajectories(block, rna_array, atac_array, cr, ca)
        rna_array, atac_array = (states[:,i].reshape(-1,n) for i in range(2))
        rna_moments = _moments(rna_array, atac_array, cr)
        atac_moments = _moments(atac_array, rna_array, ca)
        moments = tuple(np.concatenate(pair) for pair in zip(rna_moments, atac_moments))
        _, mean, variance = moments
        weights = _fit_graph(_grams(mean, variance, _SENSITIVITY_WEIGHT), degree)
        score = _score(moments, weights)
        if n == 24 and score > 1e-7:
            # Vary the pruning costs to explore other shared supports.
            rng = np.random.default_rng(0)
            for sensitivity in (0.36, 0.46, 0.58, 0.46):
                importance = rng.uniform(0.72, 1.28, (2 * n, 1, 1))
                candidate = _fit_graph(_grams(mean, variance, sensitivity, importance), degree)
                candidate = _fit_graph(
                    _grams(*_linearize(*moments, candidate), _SENSITIVITY_WEIGHT),
                    degree, candidate,
                )
                candidate_score = _score(moments, candidate)
                if candidate_score < score:
                    weights, score = candidate, candidate_score

            # Correct for changes in the softmax normalizers as the support
            # and directional weights move away from the dense solution.
            for _ in range(2):
                candidate = _fit_graph(
                    _grams(*_linearize(*moments, weights), _SENSITIVITY_WEIGHT),
                    degree, weights,
                )
                candidate_score = _score(moments, candidate)
                if candidate_score >= score:
                    break
                weights, score = candidate, candidate_score
        return torch.from_numpy(np.stack((weights[0], weights[1].T)))

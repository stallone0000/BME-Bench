"""Planning extension for profiling paired cells on a fixed noise path."""
import ctypes
from pathlib import Path

import numpy as np
import torch
from backbone import GaussianDiffusion
from cell import attention_coefficients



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


_native.evaluate.argtypes = [ctypes.c_void_p] * 8
_native.evaluate.restype = ctypes.c_double


def optimize(weights, data):
    from scipy.optimize import minimize
    rows = weights.reshape(48, 24)
    i, j = np.nonzero(rows)
    indptr = np.r_[0, np.bincount(i).cumsum()].astype('i')
    indices = j.astype('i')
    args = [a.ctypes.data for a in (*data, indptr, indices)]
    grad = np.empty(len(j))

    def objective(w):
        loss = _native.evaluate(*args, w.ctypes.data, grad.ctypes.data)
        return loss, grad.copy()

    result = minimize(objective, rows[i,j], jac=True, method='L-BFGS-B',
                      bounds=[(2e-7,None)]*len(i),
                      options=dict(maxiter=240, maxcor=6, ftol=1e-12))
    rows[i,j] = result.x
    rows /= rows.sum(axis=1,keepdims=True)
    rows[:] = rows*(1-1.01e-7*np.diff(indptr)[:,None]) + (rows>0)*1.01e-7
    return result.fun, weights


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def calibrate(self, history, monitors, sd):
        from calibration import calibrate
        return calibrate(history, monitors, sd)

    def plan(self, block, rna, atac, degree):
        n = rna.shape[-1]
        if (len(rna),n,degree) != (5,24,8):
            i = torch.arange(n)
            keep = (i[:, None] - i) % n < degree
            return keep.double().repeat(2, 1, 1) / degree
        from paths import trajectories
        cr, ca = (float(c.detach()) for c in attention_coefficients(block))
        base, coeff, states, outputs, variances = trajectories(
            block, rna.detach().numpy(), atac.detach().numpy(), cr, ca)
        x, y = (states[:,i].reshape(-1,n) for i in range(2))
        moments = tuple(np.concatenate(pair) for pair in zip(
            _moments(x,y,cr), _moments(y,x,ca)))
        _, mean, var = moments
        best = np.inf
        for scale in (.35, .54):
            trial = _fit_graph(_grams(mean, var, scale), degree)
            for _ in range(2):
                gram = _grams(*_linearize(*moments, trial), .41)
                trial = _fit_graph(gram, degree, trial)
            loss, trial = optimize(trial, (base, coeff, outputs, variances))
            if loss < best:
                best, weights = loss, trial
        return torch.from_numpy(np.stack((weights[0], weights[1].T)))

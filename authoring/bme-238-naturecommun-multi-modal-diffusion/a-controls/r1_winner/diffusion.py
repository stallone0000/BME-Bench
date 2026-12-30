"""Planning extension for profiling paired cells on a fixed noise path."""
import ctypes
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from backbone import GaussianDiffusion
from cell import attention_coefficients

_library = ctypes.CDLL(str(Path(__file__).with_name("_profile.so")))
_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_library.plan_graph.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, _array, _array, ctypes.c_int, _array,
]
_library.plan_graph.restype = None
_library.update_graph.argtypes = [ctypes.c_int, ctypes.c_int, _array, _array, _array, _array]
_library.update_graph.restype = None
_library.replay_loss.argtypes = [ctypes.c_int, ctypes.c_int, _array, _array, _array, _array]
_library.replay_loss.restype = ctypes.c_double


def _refine(levels, features, base, scales, weights):
    """Fit the retained weights against the states reached by sparse feedback."""
    retained = weights > 0
    gradient = np.empty_like(weights)
    floor = 1e-7

    def objective(values):
        weights[retained] = values
        loss = _library.replay_loss(levels, features, base, scales, weights, gradient)
        return loss, gradient[retained]

    result = minimize(
        objective, weights[retained], jac=True, method="L-BFGS-B",
        bounds=[(floor, None)] * int(retained.sum()),
        options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
    )
    weights[retained] = result.x
    # Project to unit mass while retaining a lower bound on every selected pair.
    weights /= weights.sum(axis=-1, keepdims=True)
    weights *= 1 - floor * retained.sum(axis=-1, keepdims=True)
    weights[retained] += floor
    return _library.replay_loss(levels, features, base, scales, weights, gradient)


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        levels, features = rna.shape
        base = np.stack((rna.detach().numpy(), atac.detach().numpy()), axis=1)
        base = np.ascontiguousarray(base)
        scales = np.array([coefficient.item() for coefficient in attention_coefficients(block)])
        # Rank complete shared graphs by their replay loss after refitting.
        best_loss = float("inf")
        for variant in range(4 if features == 24 else 1):
            weights = np.empty((2, features, features), dtype=np.float64)
            _library.plan_graph(levels, features, degree, base, scales, variant, weights)
            loss = _refine(levels, features, base, scales, weights) if features == 24 else 0.0
            if loss < best_loss:
                best_loss, best = loss, weights
        if features == 24 and np.min(np.abs(scales[2:])) > 0.1:
            revised = np.empty_like(best)
            _library.update_graph(levels, features, base, scales, best, revised)
            if _refine(levels, features, base, scales, revised) < best_loss:
                best = revised
        best[1] = best[1].T.copy()
        return torch.from_numpy(best)

"""Joint inference on intersecting paths of a sparse count assay."""

import numpy as np
import torch
from counts import log_nb_positive


def norm(x):
    return x / x.sum(-1, keepdims=True)


class Trace:
    """Messages arriving from both sides, excluding the local observation."""

    def __init__(self, index, base, hazard):
        self.index = index.T.copy()
        self.base = np.array(base)
        self.hazard = hazard
        self.message = np.broadcast_to(self.base, (index.size, len(base))).copy()

    def update(self, local):
        # The reset component has rank one. Its reversal in stationarity
        # has the same kernel, so scan both directions together.
        e = local[self.index]
        x = np.concatenate([e, e[::-1]], axis=1)
        predicted = np.empty_like(x)
        predicted[0] = self.base
        h = self.hazard
        for i in range(1, len(x)):
            predicted[i] = (1 - h) * norm(predicted[i - 1] * x[i - 1]) + h * self.base
        left, right = np.split(predicted, 2, axis=1)
        right = right[::-1]
        cavity = norm(left * right / self.base)
        self.message[self.index] = cavity

        # Boundary probability includes resets back into the same state.
        a = norm(left[:-1] * e[:-1])
        b = norm(right[1:] * e[1:])
        jump = h / (h + (1 - h) * (a * b / self.base).sum(-1))
        self.hazard = np.clip(0.45 * h + 0.55 * jump.mean(), 0.025, 0.45)
        totals = norm(cavity * e).sum((0, 1))
        self.base = norm(0.4 * self.base + 0.6 * norm(totals + 20))


def likelihood(x, d, theta, templates, gain):
    # For fixed depth the state-dependent part of the NB log mass is
    # affine in the observation, which avoids a dense cell x state x gene cube.
    out = np.empty((len(d), len(templates)))
    th = torch.from_numpy(theta)
    for size in np.unique(d):
        ix = d == size
        mean = torch.from_numpy(size * gain * templates)
        zero = log_nb_positive(torch.zeros_like(mean), mean, th).numpy()
        slope = np.log(mean.numpy() / (mean.numpy() + theta))
        out[ix] = x[ix] @ slope.T + zero.sum(1)
    out -= out.max(1, keepdims=True)
    return np.exp(out)


def estimate(p, theta, x, d, bg, indices, spike, exposure):
    measured = x[0] >= 0
    x = x[:, measured].astype(float)
    theta = theta[measured]
    spike = spike[measured]
    fractions = np.linspace(0.02, 0.60, 9)
    mixed = p[:, None, :] * (1 - fractions[:, None]) + fractions[:, None] * bg
    mixed = mixed.reshape(-1, len(bg))[:, measured]
    line = Trace(indices[0], [0.2] * 5, 0.15)
    response = Trace(indices[1], [0.47, 0.265, 0.265], 0.15)
    bath = Trace(indices[2], np.ones(len(fractions)) / len(fractions), 0.12)
    gain = (spike + 5) / (exposure + 5)
    n = len(x)
    for step in range(10):
        if step in (0, 1, 3, 6):
            evidence = likelihood(x, d, theta, mixed, gain).reshape(n, 5, 3, -1)
        other = evidence * bath.message[:, None, None, :]
        state = other.sum(3)
        line.update((state * response.message[:, None, :]).sum(2))
        response.update((state * line.message[:, :, None]).sum(1))
        prior = line.message[:, :, None] * response.message[:, None, :]
        bath.update(np.einsum("nijk,nij->nk", evidence, prior))
        if step in (0, 2, 5):
            q = norm(
                (evidence * prior[:, :, :, None] * bath.message[:, None, None, :]).reshape(n, -1)
            )
            predicted = (q @ mixed) * d[:, None]
            precision = theta / (theta + gain * predicted)
            gain = ((x * precision).sum(0) + spike + 5) / (
                (predicted * precision).sum(0) + exposure + 5
            )
    q = norm((evidence * prior[:, :, :, None] * bath.message[:, None, None, :]).reshape(n, -1))
    q = q.reshape(n, 15, -1)
    return norm(q.sum(2)), q.sum(1) @ fractions

"""Fourth-order exponential Adams predictor/corrector for both states."""

import math
import torch
import numpy as np
from functools import lru_cache


def fold(x):
    for dim in (2, 3):
        a, b = x.chunk(2, dim)
        x = torch.cat([a + b, a - b], dim)
    return x / 2


@lru_cache(None)
def weights(nodes, left, right):
    a, w = np.polynomial.legendre.leggauss(10)
    u = left + (right - left) * (1 + a) * 0.5
    weights = []
    for node in nodes:
        b = 0.5 * (right - left) * w
        for other in nodes:
            if other != node:
                b = b * (u - other) / (node - other)
        weights.append((b.sum(), (b * 8 * np.exp(8 * (u - right))).sum()))
    return weights


def integrate_ode(probe, z0, mu, sigma, budget):
    z, b = fold(z0), fold(mu)
    pins = probe.acquired
    line = probe.observed - z
    end = math.log(1.006 / 0.006)
    mid = math.log(1.006 / 0.106)
    # Short startup steps, exact monitor node and extra resolution near data.
    sizes = np.r_[0.12, 0.35, 0.7, np.ones(12)]
    tail = np.r_[np.ones(budget - 22), np.linspace(0.95, 0.4, 6)]
    grid = np.r_[
        0.0, mid * sizes.cumsum() / sizes.sum(), mid + (end - mid) * tail.cumsum() / tail.sum()
    ]
    y, h = z, torch.zeros_like(mu)
    samples = []

    def trial(i):
        nodes = tuple(grid[max(0, len(samples) - 4) : len(samples)])
        rule = weights(nodes, grid[i - 1], grid[i])
        yy = y.clone()
        hh = h * math.exp(-8 * (grid[i] - grid[i - 1]))
        for (ky, kh), (a, c) in zip(samples[-4:], rule):
            yy.add_(ky, alpha=float(a))
            hh.add_(kh, alpha=float(c))
        return yy, hh.clamp_(0, 1)

    for i, u in enumerate(grid):
        yp, hp = trial(i) if i else (y, h)
        dt = 1.006 * math.exp(-u)
        t = min(1.0, max(0.0, 1.006 - dt))
        q = (1 - t) ** 2 + (t * sigma) ** 2
        r = q.sqrt()
        x = torch.where(pins, z + t * line, t * b + r * yp)
        v, s, d = probe(t, fold(x), hp)
        dy = (fold(v) - b) / r - (t * sigma.square() - (1 - t)) / q * yp
        e = 2 * d - s[:, :, None, None, None]
        samples.append((dt * dy.masked_fill(pins, 0), e / (1 + e)))
        if i:
            y, h = trial(i)
        if i == len(sizes):
            middle = fold(
                torch.where(
                    pins, z + 0.9 * line, 0.9 * b + (0.01 + 0.81 * sigma.square()).sqrt() * y
                )
            )
    return middle, fold(torch.where(pins, probe.observed, b + sigma * y)), h

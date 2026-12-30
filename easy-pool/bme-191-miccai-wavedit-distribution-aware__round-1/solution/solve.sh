#!/bin/bash
set -eu
cd /workspace
sed -i 's/return loss_map.mean()/return loss_map/' objective.py
cat > sampling.py <<'PY'
"""Integrate the free parity modes and the native-band risk memory."""

import math
from functools import lru_cache

import numpy as np
import torch


def parity(x):
    for axis in (2, 3):
        a, b = x.chunk(2, dim=axis)
        x = torch.cat((a + b, a - b), dim=axis)
    return 0.5 * x


@lru_cache(None)
def rule(left, right, nodes):
    # Polynomial product integration in log time, with exponential decay
    # retained inside the quadrature for the memory equation.
    grid, weights = np.polynomial.legendre.leggauss(10)
    pos = left + (grid + 1) * (right - left) / 2
    w = weights * (right - left) / 2
    basis = np.ones((len(nodes), len(pos)))
    for j, a in enumerate(nodes):
        for b in nodes:
            if a != b:
                basis[j] *= (pos - b) / (a - b)
    return pos, w, basis, basis @ (8 * w * np.exp(8 * (pos - right)))


def integrate_ode(probe, z0, mu, sigma, budget):
    mask = probe.acquired
    start, center = parity(z0), parity(mu)
    line = probe.observed - start
    variance = sigma.square()
    end = math.log(1.006 / 0.006)
    monitor = math.log(1.006 / 0.106)
    # Resolve the initial filling transient and cluster near the data end.
    sizes = np.ones(budget - 1)
    sizes[:3] = [0.24, 0.53, 0.82]
    sizes[-9:] = np.linspace(0.96, 0.34, 9)
    mesh = np.r_[0.0, sizes.cumsum()] * (end / sizes.sum())
    samples = []
    history = []
    shifts = []

    def advance(state, left, right, width):
        y, h = state
        n = min(width, len(history))
        nodes = tuple(mesh[len(history) - n : len(history)])
        pos, w, basis, exp_weights = rule(left, right, nodes)
        h = h * math.exp(-8 * (right - left))
        for value, coeff in zip(history[-n:], exp_weights):
            h.add_(value, alpha=float(coeff))
        dy = torch.zeros_like(y)
        # The mixing shift multiplies d(t*sigma/r). Resolve this measure
        # separately for every coefficient, including the last thin bands.
        for u, weight, factors in zip(pos, w, basis.T):
            dt = 1.006 * math.exp(-u)
            t = 1.006 - dt
            q = (1 - t) ** 2 + t * t * variance
            delta = torch.zeros_like(y)
            for value, coeff in zip(shifts[-n:], factors):
                delta.add_(value, alpha=float(coeff))
            dy.addcdiv_(delta, q * q.sqrt(), value=float(weight * (1 - t) * dt))
        return y + sigma * dy, h

    state = start, torch.zeros_like(mu)
    anchor = 0
    for i, u in enumerate(mesh):
        y, h = state if not i else advance(state, mesh[anchor], u, 4 if i <= 6 else 5)
        t = min(1 - 1e-9, 1.006 * (1 - math.exp(-u)))
        r = ((1 - t) ** 2 + t * t * variance).sqrt()
        x = torch.where(mask, start + t * line, t * center + r * y)
        v, logs, density = probe(t, parity(x), h.clamp(0, 1))
        innovation = 2 * density - logs[:, :, None, None, None]
        history.append(innovation / (1 + innovation))
        shift = (
            (parity(v) - center - (t * variance - (1 - t)) / r * y)
            * r.square()
            / ((1 - t) * sigma)
        )
        shifts.append(shift.masked_fill(mask, 0))
        samples.append((y, logs[:, :, None, None, None]))
        if i >= 2:
            right = mesh[anchor + 1]
            if mesh[anchor] < monitor <= right:
                m, _ = advance(state, mesh[anchor], monitor, 6)
                mid = 0.9 * center + (0.01 + 0.81 * variance).sqrt() * m
                middle = parity(torch.where(mask, start + 0.9 * line, mid))
            state = advance(state, mesh[anchor], right, 6)
            anchor += 1
    y, _ = advance(state, mesh[anchor], end, 6)
    # Evaluate the causal convolution at the terminal time using two-sided
    # interpolation of the smooth data and exact Gaussian velocity factors.
    h = torch.zeros_like(mu)
    for i in range(len(mesh) - 1):
        if end - mesh[i + 1] > 3.5:
            continue
        j = min(max(0, i - 2), len(mesh) - 6)
        pos, w, basis, _ = rule(mesh[i], mesh[i + 1], tuple(mesh[j : j + 6]))
        for u, wt, factors in zip(pos, w, basis.T):
            t = 1.006 * (1 - math.exp(-u))
            q = (1 - t) ** 2 + t * t * variance
            d, z = torch.zeros_like(mu), torch.zeros_like(mu)
            s = torch.zeros_like(samples[0][1])
            for k, coeff in enumerate(factors, start=j):
                d.add_(shifts[k], alpha=float(coeff))
                z.add_(samples[k][0], alpha=float(coeff))
                s.add_(samples[k][1], alpha=float(coeff))
            v = center + (t * variance - (1 - t)) / q.sqrt() * z + (1 - t) * sigma / q * d
            e = (parity(torch.where(mask, line, v)) - mu).square() * (-s).exp()
            h.add_(e / (1 + e), alpha=float(8 * wt * math.exp(8 * (u - end))))
    final = torch.where(mask, probe.observed, center + sigma * y)
    return middle, parity(final), h.clamp(0, 1)
PY

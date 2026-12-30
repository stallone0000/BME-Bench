#!/bin/bash
set -eu
cd /workspace
sed -i 's/return loss_map.mean()/return loss_map/' objective.py
cat > sampling.py <<'PY'
"""Conditional Gaussian bridge with two coupled confidence timescales."""

import math
import numpy as np
import torch


def group(x):
    return torch.stack([b for a in x.chunk(2, 2) for b in a.chunk(2, 3)], -1)


def native(x):
    a, b, c, d = x.unbind(-1)
    return torch.cat([torch.cat([a, b], 3), torch.cat([c, d], 3)], 2)


def spread(x):
    return (
        2 * x + torch.cat([x[:, :, :1], x[:, :, :-1]], 2) + torch.cat([x[:, :, 1:], x[:, :, -1:]], 2)
    ) / 4


def mv(matrix, x):
    return (matrix @ x.unsqueeze(-1)).squeeze(-1)


class Bridge:
    def __init__(self, probe, z, mu, sigma):
        active = group(probe.acquired)[0, 0, 0, 0, 0]
        A = probe.encoding[..., active, :]
        rhs = group(probe.observed)[..., active]
        # Decompose the free subspace once. Diagonalize its restricted precision.
        N = torch.linalg.qr(A.mT, mode="complete").Q[..., A.size(-2) :]
        d = group(sigma).square()
        B = d.unsqueeze(-1) * A.mT
        self.center = group(mu) + mv(
            B, torch.linalg.solve(A @ B, (rhs - mv(A, group(mu))).unsqueeze(-1)).squeeze(-1)
        )
        eig, rotation = torch.linalg.eigh(N.mT @ (N / d.unsqueeze(-1)))
        self.U = N @ rotation
        self.s = eig.rsqrt()
        self.var = self.s.square()
        self.y0 = mv(self.U.mT, group(z))
        self.base = group(z) - mv(self.U, self.y0)
        self.line = self.center - self.base

    def x(self, t, y):
        r = ((1 - t) ** 2 + t * t * self.var).sqrt()
        return native(self.base + t * self.line + mv(self.U, r * y))

    def mode(self, t, y, v):
        r2 = (1 - t) ** 2 + t * t * self.var
        dv = mv(self.U.mT, group(v) - self.line)
        return (dv * r2 - r2.sqrt() * (t * self.var - (1 - t)) * y) / ((1 - t) * self.s)


OFFSET = 1.0035


def clock(t):
    return math.log(OFFSET / (OFFSET - t))


def weights(a, b, nodes, spread_scale):
    u, w = np.polynomial.legendre.leggauss(7)
    pos = (a + b) / 2 + u * (b - a) / 2
    # Local radial interpolation with a constant trend. The initial
    # risk relaxation requires a shorter correlation length.
    n = np.array(nodes)
    scale = spread_scale + (1.04 - spread_scale) * min(1.0, max(0.0, b - 1.8))

    def kernel(x):
        return np.exp(-0.5 * ((x[:, None] - n) / scale) ** 2)

    matrix = kernel(n) + 1.0e-10 * np.eye(len(n))
    ones = np.ones((len(n), 1))
    system = np.block([[matrix, ones], [ones.T, np.zeros((1, 1))]])
    target = np.c_[kernel(pos), np.ones(len(pos))]
    basis = np.linalg.solve(system, target.T).T[:, :-1]
    dt = OFFSET * np.exp(-pos)
    t = OFFSET - dt
    measure = w * dt * (b - a) / 2
    width = math.log((1.006 - OFFSET + OFFSET * math.exp(-a)) / (1.006 - OFFSET + OFFSET * math.exp(-b)))
    age = np.log((1.006 - t) / (1.006 - OFFSET + OFFSET * math.exp(-b)))
    relax = [basis.T @ (measure * rate * np.exp(-rate * age) / (1.006 - t)) for rate in (10.0, 1.75)]
    return (
        t,
        measure,
        torch.from_numpy(basis),
        width,
        torch.tensor(np.array(relax)),
        torch.tensor(np.stack([measure * r * np.exp(-r * age) / (1.006 - t) for r in (10.0, 1.75)])),
    )


def mix(w, samples):
    values = torch.stack(samples)
    return (w @ values.flatten(1)).view(len(w), *values.shape[1:])


def integrate_ode(probe, z0, mu, sigma, budget):
    op = Bridge(probe, z0, mu, sigma)
    spread_scale = min(1.04, max(0.72, 6 * float(op.s.max())))
    mesh = np.ones(budget - 1)
    mesh[:3] = [0.14, 0.36, 0.68]
    mesh[-4:] = [0.93, 0.84, 0.7, 0.48]
    grid = np.r_[0.0, mesh.cumsum()] * (clock(1 - 1e-8) / mesh.sum())
    grid = tuple(map(float, grid))
    modes, risks, variances = [], [], []

    def step(left, right, state, order):
        y, h, l = state
        nodes = grid[max(0, len(modes) - order) : len(modes)]
        times, measure, basis, width, relax, _ = weights(left, right, nodes, spread_scale)
        # Integrate mode offsets against each eigenchannel's own d(t*s/r).
        t = torch.from_numpy(times).view(-1, 1)
        r2 = (1 - t).square() + t.square() * op.var.flatten()
        jac = ((1 - t) * torch.from_numpy(measure[:, None])) / (r2 * r2.sqrt())
        coeff = basis.T @ jac
        delta = (coeff * torch.stack(modes[-order:]).flatten(1)).sum(0)
        yn = y + op.s * delta.view_as(y)
        # Exact triangular exponential propagator with interpolated sources.
        fast, slow = mix(relax, risks[-order:])
        eh, el = math.exp(-10 * width), math.exp(-1.75 * width)
        hn = eh * h + fast
        ln = el * l + spread((1.75 * (el - eh) * h + 10 * slow - 1.75 * fast) / 8.25)
        return yn, hn, ln

    anchor = 0
    state = op.y0, torch.zeros_like(z0), probe.carry
    monitor = clock(0.9)
    middle = None
    path = [op.y0]
    for i, u in enumerate(grid):
        y, h, l = step(grid[anchor], u, state, 5) if i else state
        t = -OFFSET * math.expm1(-u)
        v, logs, score = probe(t, op.x(t, y), (0.6 * h + 0.4 * l).clamp(0, 1))
        e = 2 * score - logs[:, :, None, None, None]
        variances.append(logs)
        risks.append(e / (1 + e))
        modes.append(op.mode(t, y, v))
        # Delay committing a subinterval until its centered stencil is available.
        if i >= 3:
            left, right = grid[anchor : anchor + 2]
            if left < monitor <= right:
                middle = op.x(0.9, step(left, monitor, state, 7)[0])
            state = step(left, right, state, 7)
            path.append(state[0])
            anchor += 1
    for right in (*grid[anchor + 1 : -1], clock(1.0)):
        state = step(grid[anchor], right, state, 7)
        path.append(state[0])
        anchor += 1
    y, h, l = state
    # Reintegrate the confidence source using the corrected trajectory.
    # Preserve the exact velocity scales inside the nonlinear score.
    h, l = torch.zeros_like(z0), probe.carry
    edges = (*grid[:-1], clock(1.0))
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        j = min(max(i - 3, 0), budget - 8)
        sel = slice(j, j + 8)
        times, _, basis, width, _, w = weights(a, b, grid[sel], spread_scale)
        t = torch.from_numpy(times).view(-1, 1, 1, 1, 1, 1, 1)
        r2 = (1 - t).square() + t.square() * op.var
        u = mix(basis, path[sel])
        delta = mix(basis, modes[sel])
        s = mix(basis, variances[sel])[..., None, None, None]
        speed = (t * op.var - (1 - t)) * u / r2.sqrt() + (1 - t) * op.s * delta / r2
        v = native((op.line + mv(op.U, speed)).flatten(0, 1)).view(len(times), *mu.shape)
        e = (-s).exp() * (v - mu).square()
        fast, slow = (w @ (e / (1 + e)).flatten(1)).view(2, *mu.shape)
        eh, el = math.exp(-10 * width), math.exp(-1.75 * width)
        l = el * l + spread((1.75 * (el - eh) * h + 10 * slow - 1.75 * fast) / 8.25)
        h = eh * h + fast
    return middle, op.x(1.0, y), (0.6 * h + 0.4 * l).clamp(0, 1)
PY

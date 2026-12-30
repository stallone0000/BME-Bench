"""Budgeted integration of the coupled coefficient and risk fields."""

import math

import numpy as np
import torch


_RISK_NODES, _RISK_WEIGHTS = np.polynomial.legendre.leggauss(7)
_MODE_NODES, _MODE_WEIGHTS = np.polynomial.legendre.leggauss(5)
_CLOCK_OFFSET = 0.0015
_RISK_OFFSET = 0.006
_MONITOR_TIME = 0.9
_MODE_LIMIT = 2.54
_COMMIT_LIMIT = _MODE_LIMIT - 1e-12
_STENCIL = 7
_LAG = 2
_PREDICT = 5
_GRID_OFFSET = 0.00085
_EARLY_WEIGHT = 2.3
_LAST_QUERY = 1.0 - 1e-7
_START_STEP = (0.125, 0.25, 0.5)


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


def _clock(t):
    return -math.log1p(-t / (1 + _CLOCK_OFFSET))


def _time(clock):
    return -(1 + _CLOCK_OFFSET) * math.expm1(-clock)


def _query_grid(budget):
    if budget == 1:
        return np.array([0.0])

    # Grade the first few steps while the interpolation stencil fills.
    increments = [_START_STEP[i] if i < len(_START_STEP) else 1.0 for i in range(budget - 1)]
    fractions = np.concatenate(([0.0], np.cumsum(increments))) / sum(increments)
    end = -math.log1p(-_LAST_QUERY / (1 + _GRID_OFFSET))
    # Allow extra resolution early, where memory starts from zero.
    target = fractions * (end + _EARLY_WEIGHT * _LAST_QUERY)
    lower = np.zeros_like(target)
    upper = np.full_like(target, end)
    for _ in range(48):
        center = (lower + upper) / 2
        below = center - _EARLY_WEIGHT * (1 + _GRID_OFFSET) * np.expm1(-center) < target
        lower = np.where(below, center, lower)
        upper = np.where(below, upper, center)
    times = -(1 + _GRID_OFFSET) * np.expm1(-(lower + upper) / 2)
    grid = -np.log1p(-times / (1 + _CLOCK_OFFSET))
    grid[0] = 0.0
    # At t=1 the velocity no longer reveals the mode offset.
    grid[-1] = _clock(_LAST_QUERY)
    return grid


def _lagrange(nodes, points):
    basis = np.ones((len(nodes), *points.shape))
    for i, node in enumerate(nodes):
        others = np.delete(nodes, i)
        others = others.reshape(-1, *([1] * points.ndim))
        ratios = (points - others) / (node - others)
        basis[i] = ratios.prod(axis=0)
    return basis


class _Quadrature:
    def __init__(self, op, mu):
        self.op = op
        self.sigma = op.s
        self.sigma_squared = op.var
        self.noise = op.y0
        self.mu = mu

    def _mode_integrals(self, start, ends, nodes, mode_fields):
        half_widths = (ends - start) / 2
        points = (start + ends[:, None]) / 2 + half_widths[:, None] * _MODE_NODES
        times = torch.from_numpy((-(1 + _CLOCK_OFFSET) * np.expm1(-points)).reshape(-1, 1))
        remaining = 1 - times
        radius_squared = remaining.square() + times.square() * self.sigma_squared.flatten()
        # The normalized state integrates the mode against d(t * sigma / r).
        measure = (
            remaining
            * (remaining + _CLOCK_OFFSET)
            * self.sigma.flatten()
            / (radius_squared * radius_squared.sqrt())
        )
        basis = _lagrange(nodes, points)
        weighted_basis = basis * half_widths[:, None] * _MODE_WEIGHTS
        weights = torch.bmm(
            torch.from_numpy(weighted_basis).permute(1, 0, 2),
            measure.reshape(len(ends), len(_MODE_NODES), -1),
        )
        increments = (weights * mode_fields).sum(dim=1)
        return increments.reshape(len(ends), *self.sigma.shape)

    def advance(self, start, end, state, nodes, modes, logs, *, history=True):
        """Integrate the interpolated forcing with the exact linear kernels."""
        offset, h, l = state
        mode_fields = torch.stack(modes).flatten(1)
        if not history:
            (increment,) = self._mode_integrals(start, np.array([end]), nodes, mode_fields)
            return offset + increment, h, l

        # The risk kernel is exponential in the relaxation clock.
        end_time = _time(end)
        remaining_risk_time = _RISK_OFFSET + 1 - end_time
        elapsed = math.log((_RISK_OFFSET + 1 - _time(start)) / remaining_risk_time)
        ages = elapsed / 2 * (1 - _RISK_NODES)
        times = end_time - remaining_risk_time * np.expm1(ages)
        points = -np.log1p(-times / (1 + _CLOCK_OFFSET))
        increments = self._mode_integrals(start, np.append(points, end), nodes, mode_fields)

        # Reconstruct the velocity inside the interval. This keeps the known
        # per-voxel changes in r and r' out of the polynomial fit for risk.
        basis = torch.from_numpy(_lagrange(nodes, points).T.copy())
        mode = (basis @ mode_fields).reshape(len(points), *self.sigma.shape)
        mode = mode.clamp(-_MODE_LIMIT, _MODE_LIMIT)
        log_fields = torch.stack(logs).flatten(1)
        log_variance = (basis @ log_fields).reshape(len(points), *logs[0].shape)
        log_variance = log_variance.clamp(-10, 10)
        t = torch.from_numpy(times).reshape(-1, *([1] * self.sigma.ndim))
        remaining = 1 - t
        radius_squared = remaining.square() + t.square() * self.sigma_squared
        standardized = self.noise + offset + increments[:-1]
        free_velocity = (
            t * self.sigma_squared - remaining
        ) * standardized / radius_squared.sqrt() + remaining * self.sigma * mode / radius_squared
        velocity = native((self.op.line + mv(self.op.U, free_velocity)).flatten(0, 1))
        velocity = velocity.view(len(points), *self.mu.shape)
        energy = (-log_variance).exp() * (velocity - self.mu).square()
        risk = energy / (1 + energy)

        def forcing(rate):
            weights = 0.5 * rate * elapsed * _RISK_WEIGHTS * np.exp(-rate * ages)
            return (torch.from_numpy(weights) @ risk.flatten(1)).reshape(self.mu.shape)

        fast, slow = forcing(10), forcing(1.75)
        eh, el = math.exp(-10 * elapsed), math.exp(-1.75 * elapsed)
        return (
            offset + increments[-1],
            eh * h + fast,
            el * l + spread((1.75 * (el - eh) * h + 10 * slow - 1.75 * fast) / 8.25),
        )


def _forecast_size(nodes, modes):
    count = min(_PREDICT, len(nodes))
    if count == _PREDICT and len(nodes) > count:
        # Prefer the shorter stencil if it predicted the last sample better.
        recent = modes[-1]
        errors = []
        for size in (count - 1, count):
            basis = _lagrange(nodes[-size - 1 : -1], nodes[-1:])
            estimate = sum(
                float(weight) * mode for weight, mode in zip(basis[:, 0], modes[-size - 1 : -1])
            )
            errors.append((estimate - recent).abs().mean().item())
        if errors[1] > errors[0]:
            count -= 1
    return count


def integrate_ode(probe, z0, mu, sigma, budget):
    op = Bridge(probe, z0, mu, sigma)
    quadrature = _Quadrature(op, mu)
    grid = _query_grid(budget)
    monitor = _clock(_MONITOR_TIME)

    def coefficient_state(t, offset):
        return op.x(t, op.y0 + offset)

    def evaluate(t, state):
        offset, h, l = state
        y = op.y0 + offset.clamp(-_MODE_LIMIT, _MODE_LIMIT)
        v, logs, _ = probe(t, op.x(t, y).clamp(-32, 32), (0.6 * h + 0.4 * l).clamp(0, 1))
        return op.mode(t, y, v).clamp(-_MODE_LIMIT, _MODE_LIMIT), logs[:, :, None, None, None]

    anchor_state = (torch.zeros_like(op.y0), torch.zeros_like(z0), probe.carry)
    anchor = 0
    modes, logs = [], []
    middle = None
    state = anchor_state
    for i, clock in enumerate(grid):
        mode, log_variance = evaluate(_time(clock), state)
        modes.append(mode)
        logs.append(log_variance)

        first = max(0, i + 1 - _STENCIL)
        nodes = grid[first : i + 1]
        mode_stencil = modes[first : i + 1]
        log_stencil = logs[first : i + 1]

        # Correct each interval once it has samples on both sides. Forecast
        # from that corrected state to supply the next probe's state and risk.
        if i > _LAG:
            end = grid[anchor + 1]
            if grid[anchor] < monitor <= end:
                middle, _, _ = quadrature.advance(
                    grid[anchor], monitor, anchor_state, nodes, mode_stencil, log_stencil, history=False
                )
            anchor_state = quadrature.advance(
                grid[anchor], end, anchor_state, nodes, mode_stencil, log_stencil
            )
            anchor += 1
        if i + 1 < budget:
            count = _forecast_size(nodes, mode_stencil)
            state = quadrature.advance(
                grid[anchor],
                grid[i + 1],
                anchor_state,
                nodes[-count:],
                mode_stencil[-count:],
                log_stencil[-count:],
            )

    if middle is None:
        middle, _, _ = quadrature.advance(
            grid[anchor], monitor, anchor_state, nodes, mode_stencil, log_stencil, history=False
        )
    offset, h, l = quadrature.advance(
        grid[anchor], _clock(1.0), anchor_state, nodes, mode_stencil, log_stencil
    )
    return (
        coefficient_state(_MONITOR_TIME, middle.clamp(-_COMMIT_LIMIT, _COMMIT_LIMIT)),
        coefficient_state(1.0, offset.clamp(-_COMMIT_LIMIT, _COMMIT_LIMIT)),
        (0.6 * h + 0.4 * l).clamp(0, 1),
    )

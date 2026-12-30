"""Budgeted integration of the coupled coefficient and risk fields."""

import math

import numpy as np
import torch


_RISK_NODES, _RISK_WEIGHTS = np.polynomial.legendre.leggauss(7)
_MODE_NODES, _MODE_WEIGHTS = np.polynomial.legendre.leggauss(5)
_CLOCK_OFFSET = 0.0015
_RISK_OFFSET = 0.006
_MONITOR_TIME = 0.9
_MODE_LIMIT = 2.15
_COMMIT_LIMIT = _MODE_LIMIT - 1e-12
_STENCIL = 7
_LAG = 2
_PREDICT = 5
_GRID_OFFSET = 0.00085
_EARLY_WEIGHT = 2.3
_LAST_QUERY = 1.0 - 1e-7
_START_STEP = (0.125, 0.25, 0.5)


def _parity_transform(field):
    for axis in (-3, -2):
        first, second = field.chunk(2, dim=axis)
        field = torch.cat((first + second, first - second), dim=axis) * math.sqrt(0.5)
    return field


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
    def __init__(self, sigma, noise, center, acquired, observed, mu):
        self.sigma = sigma
        self.sigma_squared = sigma.square()
        self.noise = noise
        self.center = center
        self.acquired = acquired
        self.measured_velocity = observed - noise
        self.mu = mu

    def _mode_integrals(self, start, ends, nodes, mode_fields):
        half_widths = (ends - start) / 2
        points = (start + ends[:, None]) / 2 + half_widths[:, None] * _MODE_NODES
        times = torch.from_numpy((-(1 + _CLOCK_OFFSET) * np.expm1(-points)).reshape(-1, 1))
        remaining = 1 - times
        radius_squared = remaining.square() + times.square() * self.sigma_squared.flatten()
        # The normalized state integrates the mode against d(t * sigma / r).
        measure = (remaining * (remaining + _CLOCK_OFFSET) * self.sigma.flatten()
                   / (radius_squared * radius_squared.sqrt()))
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
        offset, memory = state
        mode_fields = torch.stack(modes).flatten(1)
        if not history:
            increment, = self._mode_integrals(start, np.array([end]), nodes, mode_fields)
            return offset + increment, memory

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
        free_velocity = self.center + (
            (t * self.sigma_squared - remaining) * standardized / radius_squared.sqrt()
            + remaining * self.sigma * mode / radius_squared
        )
        velocity = _parity_transform(
            torch.where(self.acquired, self.measured_velocity, free_velocity)
        )
        energy = (-log_variance).exp() * (velocity - self.mu).square()
        risk = energy / (1 + energy)
        weights = 4 * elapsed * _RISK_WEIGHTS * np.exp(-8 * ages)
        forcing = torch.from_numpy(weights) @ risk.flatten(1)
        memory = memory * math.exp(-8 * elapsed) + forcing.reshape(self.sigma.shape)
        return offset + increments[-1], memory


def _forecast_size(nodes, modes):
    count = min(_PREDICT, len(nodes))
    if count == _PREDICT and len(nodes) > count:
        # Prefer the shorter stencil if it predicted the last sample better.
        recent = modes[-1]
        errors = []
        for size in (count - 1, count):
            basis = _lagrange(nodes[-size - 1:-1], nodes[-1:])
            estimate = sum(float(weight) * mode
                           for weight, mode in zip(basis[:, 0], modes[-size - 1:-1]))
            errors.append((estimate - recent).abs().mean().item())
        if errors[1] > errors[0]:
            count -= 1
    return count


def integrate_ode(probe, z0, mu, sigma, budget):
    noise = _parity_transform(z0)
    center = _parity_transform(mu)
    acquired = probe.acquired
    observed = probe.observed
    quadrature = _Quadrature(sigma, noise, center, acquired, observed, mu)
    sigma_squared = quadrature.sigma_squared
    grid = _query_grid(budget)
    monitor = _clock(_MONITOR_TIME)

    # offset = (Q(X) - t * Q(mu)) / r - Q(z0) on free entries.
    def coefficient_state(t, offset):
        radius = torch.sqrt((1 - t)**2 + t * t * sigma_squared)
        free = t * center + radius * (noise + offset)
        measured = (1 - t) * noise + t * observed
        return _parity_transform(torch.where(acquired, measured, free))

    def evaluate(t, state):
        offset, history = state
        offset = offset.clamp(-_MODE_LIMIT, _MODE_LIMIT)
        x = z0 if t == 0 else coefficient_state(t, offset)
        velocity, logs, _ = probe(t, x.clamp(-32, 32), history.clamp(0, 1))
        logs = logs[:, :, None, None, None]
        remaining = 1 - t
        radius_squared = remaining**2 + t * t * sigma_squared
        scale_derivative = t * sigma_squared - remaining
        mode = (radius_squared * (_parity_transform(velocity) - center)
                - scale_derivative * radius_squared.sqrt() * (noise + offset))
        mode = (mode / (remaining * sigma)).clamp(-_MODE_LIMIT, _MODE_LIMIT)
        return mode.masked_fill(acquired, 0), logs

    zero = torch.zeros_like(z0)
    anchor_state = (zero, zero)
    anchor = 0
    modes, logs = [], []
    middle = None
    state = anchor_state
    for i, clock in enumerate(grid):
        mode, log_variance = evaluate(_time(clock), state)
        modes.append(mode)
        logs.append(log_variance)

        first = max(0, i + 1 - _STENCIL)
        nodes = grid[first:i + 1]
        mode_stencil = modes[first:i + 1]
        log_stencil = logs[first:i + 1]

        # Correct each interval once it has samples on both sides. Forecast
        # from that corrected state to supply the next probe's state and risk.
        if i > _LAG:
            end = grid[anchor + 1]
            if grid[anchor] < monitor <= end:
                middle, _ = quadrature.advance(
                    grid[anchor], monitor, anchor_state, nodes, mode_stencil, log_stencil, history=False
                )
            anchor_state = quadrature.advance(
                grid[anchor], end, anchor_state, nodes, mode_stencil, log_stencil
            )
            anchor += 1
        if i + 1 < budget:
            count = _forecast_size(nodes, mode_stencil)
            state = quadrature.advance(
                grid[anchor], grid[i + 1], anchor_state,
                nodes[-count:], mode_stencil[-count:], log_stencil[-count:],
            )

    if middle is None:
        middle, _ = quadrature.advance(
            grid[anchor], monitor, anchor_state, nodes, mode_stencil, log_stencil, history=False
        )
    offset, history = quadrature.advance(
        grid[anchor], _clock(1.0), anchor_state, nodes, mode_stencil, log_stencil
    )
    return (
        coefficient_state(_MONITOR_TIME, middle.clamp(-_COMMIT_LIMIT, _COMMIT_LIMIT)),
        coefficient_state(1.0, offset.clamp(-_COMMIT_LIMIT, _COMMIT_LIMIT)),
        history.clamp(0, 1),
    )

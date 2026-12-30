"""Budgeted integration of an eight-band velocity field."""

import math

import torch


# Gauss–Legendre quadrature on [0, 1].
_GAUSS = (
    (0.033765242898424, 0.085662246189585),
    (0.169395306766868, 0.180380786524069),
    (0.380690406958402, 0.233956967286346),
    (0.619309593041598, 0.233956967286346),
    (0.830604693233132, 0.180380786524069),
    (0.966234757101576, 0.085662246189585),
)
_ORDER = 7
_PREDICTOR = 7
_LOOKAHEAD = 2
_CLOCK_WEIGHTS = (11.0, 0.7, 4.0, 4.0)
_STARTUP = (0.07, 0.2, 0.5)


class _Clock:
    """Allocate time nodes across the contraction scales in this volume."""

    def __init__(self, sigma):
        ordered = torch.sort(sigma.reshape(-1)).values
        last = len(ordered) - 1
        quantiles = (0.02, 0.12, 0.25, 0.42, 0.58, 0.75, 0.88, 0.98)
        self.scales = tuple(ordered[round(last * q)].item() for q in quantiles)
        self.tail = self.scales[0] * 0.75

    def __call__(self, t):
        time_weight, tail_weight, angle_weight, ratio_weight = _CLOCK_WEIGHTS
        angle_sum, ratio_sum = 0.0, 0.0
        for sigma in self.scales:
            endpoint_scale = t * sigma
            angle_sum += math.atan2(endpoint_scale, 1.0 - t)
            ratio_sum += endpoint_scale / math.hypot(endpoint_scale, 1.0 - t)
        return (
            time_weight * t
            - tail_weight * math.log1p(-t / (1.0 + self.tail))
            + (angle_weight * angle_sum + ratio_weight * ratio_sum) / len(self.scales)
        )

    def rate(self, t):
        time_weight, tail_weight, angle_weight, ratio_weight = _CLOCK_WEIGHTS
        angle_sum, ratio_sum = 0.0, 0.0
        for sigma in self.scales:
            scale = math.hypot(t * sigma, 1.0 - t)
            angle_rate = sigma / scale**2
            angle_sum += angle_rate
            ratio_sum += angle_rate * (1.0 - t) / scale
        return (
            time_weight
            + tail_weight / (1.0 - t + self.tail)
            + (angle_weight * angle_sum + ratio_weight * ratio_sum) / len(self.scales)
        )

    def time(self, u):
        lo, hi = 0.0, 1.0
        for _ in range(46):
            t = (lo + hi) / 2.0
            if self(t) < u:
                lo = t
            else:
                hi = t
        return (lo + hi) / 2.0


def _mesh(clock, budget):
    intervals = budget - 1
    startup = _STARTUP[:intervals]
    sizes = startup + (1.0,) * (intervals - len(startup))
    end = clock(1.0)
    step = end / sum(sizes)
    knots = [0.0]
    for size in sizes:
        knots.append(knots[-1] + step * size)
    knots[-1] = end
    return knots


def _lagrange(nodes, at):
    values = []
    for i, node in enumerate(nodes):
        value = 1.0
        for j, other in enumerate(nodes):
            if j != i:
                value *= (at - other) / (node - other)
        values.append(value)
    return values


def _quadrature(clock, left, right, nodes):
    width = right - left
    local_nodes = [(node - left) / width for node in nodes]
    for position, weight in _GAUSS:
        t = clock.time(left + width * position)
        dt_du = 1.0 / clock.rate(t)
        yield t, width * weight * dt_du, _lagrange(local_nodes, position)


def _interpolate(fields, factors):
    value = fields[0] * factors[0]
    for field, factor in zip(fields[1:], factors[1:]):
        value.add_(field, alpha=factor)
    return value


def _state_increment(clock, left, right, nodes, slopes, angle_slopes, mixture, sigma):
    variance = sigma.square()
    increment = torch.zeros_like(sigma)
    for t, weight, basis in _quadrature(clock, left, right, nodes):
        scale_squared = (1.0 - t) ** 2 + t * t * variance
        residual = _interpolate(slopes, basis) * ((1.0 - t) / scale_squared.sqrt())
        if mixture is not None:
            angular = _interpolate(angle_slopes, basis)
            residual = torch.where(mixture, residual, angular)
        increment.addcdiv_(residual, scale_squared, value=weight)
    return increment * sigma


def _risk(clock, knots, times, states, slopes, logs, densities, mixture, sigma):
    cost = torch.zeros_like(sigma)
    variance = sigma.square()
    count = min(_ORDER, len(knots))
    for i, left in enumerate(knots[:-1]):
        right = knots[i + 1] if i + 2 < len(knots) else clock(1.0)
        start = min(max(i - (count - 2) // 2, 0), len(knots) - count)
        stop = start + count
        for t, weight, basis in _quadrature(clock, left, right, knots[start:stop]):
            # Reconstruct velocity with the nominal scale at the quadrature
            # time, so narrow bands retain the known fast contraction.
            time_basis = _lagrange(times[start:stop], t) if t < 0.8 else basis
            log_variance = _interpolate(logs[start:stop], time_basis).clamp_(-10.0, 10.0)
            y = _interpolate(states[start:stop], basis)
            residual = _interpolate(slopes[start:stop], basis)
            scale_squared = (1.0 - t) ** 2 + t * t * variance
            rate = (t * variance - (1.0 - t)) / scale_squared.sqrt()
            velocity_error = rate * y + sigma * (1.0 - t) * residual / scale_squared
            density = 0.5 * ((-log_variance).exp() * velocity_error.square() + log_variance)
            if mixture is not None:
                sampled_density = _interpolate(densities[start:stop], basis)
                density = torch.where(mixture, density, sampled_density)
            cost.add_(density, alpha=weight)
    return cost.clamp_min_(-5.0)


def integrate_ode(probe, z0, mu, sigma, budget):
    if torch.get_num_threads() > 2:
        torch.set_num_threads(2)

    clock = _Clock(sigma)
    knots = _mesh(clock, budget)
    # The mixing residual is observable arbitrarily close to one, where its
    # multiplier is still nonzero. Integrate the remaining sliver to one.
    near_end = 1.0 - 0.0001 * clock.scales[0]
    times = [0.0] + [clock.time(u) for u in knots[1:-1]] + [near_end]
    knots[-1] = clock(near_end)
    variance = sigma.square()
    slopes, angle_slopes, states, logs, densities = [], [], [], [], []
    mixture = None

    def evaluate(t, y):
        nonlocal mixture
        scale = ((1.0 - t) ** 2 + t * t * variance).sqrt()
        scale_rate = (t * variance - (1.0 - t)) / scale
        v, log_variance, density = probe(t, t * mu + scale * y)
        # y = (x - t*mu)/scale. Divide its drift by the derivative of
        # t*sigma/scale to interpolate the bounded mixing displacement.
        angular = (v - mu - scale_rate * y) * (scale / sigma)
        residual = angular * (scale / (1.0 - t))
        bounded = residual.abs() <= 3.001
        if mixture is not None:
            mixture = mixture & bounded
        elif not bounded.all():
            # The angle coordinate has a nonzero rate even at t = 1.
            # It also handles general velocity fields such as the fixture.
            mixture = bounded
        slopes.append(residual)
        angle_slopes.append(angular)
        states.append(y)
        logs.append(log_variance[:, :, None, None, None])
        densities.append(density)

    def advance(y, anchor, right, last, order):
        start = max(0, last + 1 - order)
        return y + _state_increment(
            clock, knots[anchor], right, knots[start:last + 1],
            slopes[start:last + 1], angle_slopes[start:last + 1], mixture, sigma
        )

    middle_clock = clock(0.9)
    y = z0
    anchor = 0
    evaluate(0.0, y)
    for i in range(1, len(knots)):
        predicted = advance(y, anchor, knots[i], i - 1, _PREDICTOR)
        evaluate(times[i], predicted)
        if i >= _LOOKAHEAD:
            # Finalize each interval after observing a slope to its right.
            right = knots[anchor + 1]
            if knots[anchor] < middle_clock <= right:
                middle = advance(y, anchor, middle_clock, i, _ORDER)
            y = advance(y, anchor, right, i, _ORDER)
            anchor += 1

    last_node = len(knots) - 1
    if middle_clock > knots[anchor]:
        middle = advance(y, anchor, middle_clock, last_node, _ORDER)
    y = advance(y, anchor, clock(1.0), last_node, _ORDER)

    # Leave a small margin for the inverse/forward transform round trip.
    limit = 3.0 - 1e-10
    middle = z0 + (middle - z0).clamp(-limit, limit)
    final = z0 + (y - z0).clamp(-limit, limit)
    cost = _risk(clock, knots, times, states, slopes, logs, densities, mixture, sigma)
    return (
        0.9 * mu + (0.01 + 0.81 * variance).sqrt() * middle,
        mu + sigma * final,
        cost,
    )

"""Joint calibration from noisy, partially observed paced beats."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.optimize import lsq_linear, minimize
from scipy.signal import lfilter

from .plant import FS, M


def _whiten(values, rho):
    """Apply the stationary AR(1) innovation filter along the sample axis."""
    out = values.copy()
    out[..., 1:] -= rho * values[..., :-1]
    out[..., 0] *= np.sqrt(1 - rho**2)
    return out


class _Capture:
    def __init__(self, data):
        self.center = data["center"]
        self.width = data["width"]
        order = np.argsort(data["u"])
        self.u = data["u"][order]
        self.phase = data["phase"][order]
        self.rho = data["rho"]
        self.beat, lead = np.where(np.isfinite(data["y"][order, :, 0]))
        y = data["y"][order[self.beat], lead]
        sigma = data["sigma"][order[self.beat], lead]
        self.noise = sigma * np.sqrt(1 - self.rho**2)
        self.y = _whiten(y, self.rho) / self.noise[:, None]
        size = y.shape[-1]
        self.baseline = _whiten(
            np.stack((np.ones(size), np.linspace(-1, 1, size))), self.rho
        ).T
        samples = np.arange(size)
        self.steps = (
            (samples[None, :] == samples[1:, None])
            + (1 - self.rho) * (samples[None, :] > samples[1:, None])
        )
        self.onset = np.zeros(len(y), dtype=int)

        # Fit coefficients at u = -1 and +1, so their physical limits are boxes.
        mix = M[lead, :, None] * (
            0.5 * (1 + self.u[self.beat, None] * np.array([-1, 1]))
        )[:, None, :]
        self.gain_map = (np.eye(5)[None, :, None, :, None]
                         * mix[:, None, :, None, :]).reshape(-1, 5, 80)
        self.flat_gain = self.gain_map.reshape(-1, 80)
        self.slope_precision = np.zeros(40)

        # The coordinates span the jitter subspace with zero mean and zero trend.
        self.jitter_map = 0.10 * null_space(np.stack((np.ones(len(self.u)), self.u)))
        geometry = np.zeros((len(self.u), 10, 15 + self.jitter_map.shape[1]))
        diagonal = np.arange(5)
        geometry[:, diagonal, diagonal] = self.width
        geometry[:, diagonal, 5 + diagonal] = self.u[:, None] * self.width
        geometry[:, 5 + diagonal, 10 + diagonal] = self.width
        geometry[:, :5, 15:] = self.jitter_map[:, None, :]
        self.geometry = geometry
        self.size = geometry.shape[-1]

        # Downweight unusually sharp innovations while finding an initial fit.
        diff = np.diff(y, prepend=y[:, :1], axis=-1)
        local = median_filter(diff, size=(1, 7), mode="nearest")
        sharpness = np.abs(diff - local) / self.noise[:, None]
        weights = np.minimum(1, 10 / np.maximum(sharpness, 1))
        self.set_weights(weights)

    def set_weights(self, weights):
        self.sqrt_weights = np.sqrt(weights)
        step = self.steps[np.maximum(self.onset - 1, 0)]
        step = step * (self.onset != 0)[:, None]
        design = np.concatenate((np.broadcast_to(self.baseline, (*step.shape, 2)),
                                 step[..., None]), axis=-1)
        self.q = np.linalg.qr(self.sqrt_weights[..., None] * design)[0]
        self.q[self.onset == 0, :, 2] = 0
        weighted_y = (self.sqrt_weights * self.y)[..., None]
        self.target = self.project(weighted_y)

    def project(self, values):
        return values - self.q @ (self.q.transpose(0, 2, 1) @ values)

    def templates(self, center, width, phase, derivatives):
        delta = (phase[:, :-1, None] - center[:, None, :] + np.pi) % (2 * np.pi) - np.pi
        ratio = delta / width
        bell = np.exp(-0.5 * ratio**2)
        force = -delta * bell
        if derivatives:
            force = np.concatenate((force, (1 - ratio**2) * bell,
                                    force * ratio**2 / width), axis=-1)
        voltage = lfilter([1 / FS], [1, -(1 - 1 / FS)],
                          np.pad(force.transpose(0, 2, 1), ((0, 0), (0, 0), (1, 0))))
        return _whiten(voltage, self.rho).transpose(0, 2, 1)

    def initial_geometry(self):
        # Scan a common phase displacement per beat with the nominal landmarks.
        scores = []
        shifts = np.linspace(-0.24, 0.24, 17)
        for shift in shifts:
            center = np.broadcast_to(self.center + shift, (len(self.u), 5))
            basis = self.templates(center, self.width, self.phase, False)
            design = self.project(self.sqrt_weights[..., None] * basis[self.beat])
            gram = design.transpose(0, 2, 1) @ design
            cross = design.transpose(0, 2, 1) @ self.target
            ridge = 1e-9 * np.trace(gram, axis1=1, axis2=2) + 1e-16
            coefficients = np.linalg.solve(gram + ridge[:, None, None] * np.eye(5), cross)
            explained = (cross * coefficients).sum(axis=(1, 2)) / self.noise**2
            scores.append(np.bincount(self.beat, explained, minlength=len(self.u))
                          - (shift / 0.10)**2)
        shifts = shifts[np.argmax(scores, axis=0)]
        common = np.linalg.lstsq(np.stack((np.ones(len(self.u)), self.u), axis=1),
                                 shifts, rcond=None)[0]
        return np.r_[common[0] / self.width, common[1] / self.width,
                     np.zeros(5), self.jitter_map.T @ shifts / 0.10**2]

    def parameters(self, x):
        return (self.center + self.width * x[:5], self.width * x[5:10],
                self.width * (1 + x[10:15]), self.jitter_map @ x[15:])

    def evaluate(self, x, derivatives=True, gain_covariance=False):
        c, d, width, jitter = self.parameters(x)
        centers = c + self.u[:, None] * d + jitter[:, None]
        basis = self.templates(centers, width, self.phase, derivatives)
        design = self.project((self.sqrt_weights / self.noise[:, None])[..., None]
                              * basis[self.beat])
        template = design[..., :5]
        gram = template.transpose(0, 2, 1) @ template
        rhs = template.transpose(0, 2, 1) @ self.target
        normal = self.flat_gain.T @ (gram @ self.gain_map).reshape(-1, 80)
        ridge = 1e-11 * normal.diagonal() + 1e-12
        normal.flat[::81] += ridge
        pairs = np.arange(0, 80, 2)
        precision = self.slope_precision / 4
        normal[pairs, pairs] += precision
        normal[pairs + 1, pairs + 1] += precision
        normal[pairs, pairs + 1] -= precision
        normal[pairs + 1, pairs] -= precision
        rhs = self.flat_gain.T @ rhs.ravel()
        factor = cho_factor(normal, lower=True)
        endpoints = cho_solve(factor, rhs)
        free = np.ones(80, dtype=bool)
        limit = 6000 - 1e-10
        if np.max(np.abs(endpoints)) > limit:
            upper = np.tril(factor[0]).T
            result = lsq_linear(upper, upper @ endpoints,
                                bounds=(-limit, limit), method="bvls")
            endpoints = result.x
            free = result.active_mask == 0

        if gain_covariance:
            return endpoints.reshape(40, 2), cho_solve(factor, np.eye(80))

        gains = self.gain_map @ endpoints
        residual = (template @ gains[..., None] - self.target)
        # Mild regularization stabilizes landmarks with little observable drive.
        prior = np.r_[np.full(10, 2.0), np.full(5, 3.0), np.full(self.size - 15, 1.0)]
        cost = float(np.sum(residual**2) + np.dot(ridge, endpoints**2)
                     + np.dot(precision, (endpoints[1::2] - endpoints[::2])**2)
                     + np.dot(prior, x**2)) / 2
        if not derivatives:
            return cost, endpoints, basis, gains

        local = design[..., 5:] * np.concatenate((gains, gains), axis=1)[:, None, :]
        transposed = local.transpose(0, 2, 1)
        geometry = self.geometry[self.beat]
        local_map = geometry.transpose(0, 2, 1)
        gradient = (local_map @ (transposed @ residual)).sum(axis=0).ravel() + prior * x
        hessian = (local_map @ ((transposed @ local) @ geometry)).sum(axis=0)
        hessian.flat[::self.size + 1] += prior
        # Eliminate the fitted gains from the geometry's Gauss–Newton system.
        cross = self.flat_gain.T @ ((template.transpose(0, 2, 1) @ local)
                                    @ geometry).reshape(-1, self.size)
        if np.all(free):
            hessian -= cross.T @ cho_solve(factor, cross)
        elif np.any(free):
            reduced_factor = cho_factor(normal[np.ix_(free, free)])
            hessian -= cross[free].T @ cho_solve(reduced_factor, cross[free])
        return cost, gradient, 0.5 * (hessian + hessian.T)

    def stabilize_slopes(self, x):
        """Estimate the across-lead slope scale for each landmark."""
        endpoints, covariance = self.evaluate(x, derivatives=False, gain_covariance=True)
        midpoints = endpoints.mean(axis=1).reshape(8, 5)
        slopes = np.diff(endpoints, axis=1).reshape(8, 5) / 2
        even = np.arange(0, 80, 2)
        variances = (covariance.diagonal().reshape(40, 2).sum(axis=1)
                     - 2 * covariance[even, even + 1]).reshape(8, 5) / 4
        variance = (slopes**2 - variances).mean(axis=0)
        floor = 0.20**2 * np.mean(midpoints**2, axis=0) + 1
        self.slope_precision = np.tile(1 / np.maximum(variance, floor), 8)

    def residual(self, x):
        _, _, basis, gains = self.evaluate(x, derivatives=False)
        return self.y - (basis[self.beat] @ gains[..., None])[..., 0] / self.noise[:, None]

    def update_motion(self, residual, suppress_bursts):
        """Select at most one persistent step per observed trace."""
        baseline = self.baseline
        q = np.linalg.qr(baseline)[0]
        steps = self.steps
        centered_steps = steps - (steps @ q) @ q.T
        projected = residual - (residual @ q) @ q.T
        # Opposite large innovations close together indicate added white noise.
        # Reduce their leverage when locating a persistent change during a burst.
        score_weight = np.ones_like(projected)
        if suppress_bursts:
            positive = maximum_filter1d(projected, size=7, axis=1)
            negative = maximum_filter1d(-projected, size=7, axis=1)
            score_weight[(positive > 4.5) & (negative > 4.5)] = 0.08

        norms = np.maximum(np.linalg.norm(centered_steps, axis=1), 1e-12)
        scans = [np.abs(values @ centered_steps.T) / norms
                 for values in (projected, np.clip(projected, -4, 4))]
        if np.any(score_weight < 1):
            sqrt_weight = np.sqrt(score_weight)
            clean_q = np.linalg.qr(sqrt_weight[..., None] * baseline)[0]
            weighted = sqrt_weight * residual
            weighted -= (clean_q @ (clean_q.swapaxes(1, 2)
                                    @ weighted[..., None]))[..., 0]
            overlap = (clean_q.swapaxes(1, 2) * sqrt_weight[:, None, :]) @ steps.T
            variance = score_weight @ (steps**2).T - np.sum(overlap**2, axis=1)
            scans.append(np.abs((sqrt_weight * weighted) @ steps.T)
                         / np.sqrt(np.maximum(variance, 1e-12)))
        best = [np.argpartition(scan, -3, axis=1)[:, -3:] for scan in scans]
        candidate = np.concatenate((*best, np.maximum(self.onset[:, None] - 1, 0)), axis=1)
        options = np.concatenate((np.zeros_like(steps[candidate[:, :1]]),
                                  steps[candidate]), axis=1)
        design = np.concatenate((np.broadcast_to(baseline, (*options.shape, 2)),
                                 options[..., None]), axis=-1)
        design_t = design.swapaxes(-1, -2)
        scoring = score_weight[:, None, :, None]
        weight = scoring * np.minimum(1, 4 / np.maximum(np.abs(projected), 1))[:, None, :, None]
        target = residual[:, None, :, None]
        ridge = np.diag([1e-10, 1e-10, 1e-10])
        for _ in range(7):
            weighted_design_t = design_t * weight.swapaxes(-1, -2)
            coeff = np.linalg.solve(weighted_design_t @ design + ridge,
                                    weighted_design_t @ target)
            error = target - design @ coeff
            weight = scoring * np.minimum(1, 4 / np.maximum(np.abs(error), 1))
        absolute = np.abs(error[..., 0])
        loss = np.where(absolute <= 4, 0.5 * absolute**2, 4 * (absolute - 2))
        cost = np.sum(score_weight[:, None, :] * loss, axis=-1)
        cost[:, 1:] += 13
        selection = np.argmin(cost, axis=1)
        all_onsets = np.column_stack((np.zeros(len(residual), dtype=int), candidate + 1))
        self.onset = all_onsets[np.arange(len(residual)), selection]
        return error[np.arange(len(residual)), selection, :, 0]

    def reweight(self, x, detect_motion, cutoff, power):
        residual = self.residual(x)
        if detect_motion:
            residual = self.update_motion(residual, suppress_bursts=power == 2)
        else:
            weighted = (self.sqrt_weights * residual)[..., None]
            residual = self.project(weighted)[..., 0] / self.sqrt_weights
        self.set_weights(np.minimum(1, cutoff / np.maximum(np.abs(residual), 1))**power)


class _GeometryLimits:
    def __init__(self, capture):
        self.lower = np.r_[np.full(5, -0.4), np.full(5, -0.5),
                           np.maximum(-0.2, 0.035 / capture.width - 1),
                           np.full(capture.size - 15, -np.inf)]
        self.upper = np.r_[np.full(5, 0.4), np.full(5, 0.5),
                           np.minimum(0.2, 0.50 / capture.width - 1),
                           np.full(capture.size - 15, np.inf)]
        matrix = []
        limit = []
        for sign in [-1, 1]:
            timing = np.zeros((5, capture.size))
            timing[:, :5] = np.diag(capture.width)
            timing[:, 5:10] = sign * np.diag(capture.width)
            matrix.extend((timing, -timing, -np.diff(timing, axis=0)))
            limit.extend((2.95 - capture.center - 2e-10, 2.95 + capture.center - 2e-10,
                          np.diff(capture.center) - 0.04 - 2e-10))
            jitter = np.zeros((len(capture.u), capture.size))
            jitter[:, 15:] = sign * capture.jitter_map
            matrix.append(jitter)
            limit.append(np.full(len(capture.u), 0.16))
        self.matrix = np.concatenate(matrix)
        self.limit = np.concatenate(limit)

    def feasible(self, x):
        return (np.all(x >= self.lower) and np.all(x <= self.upper)
                and np.all(self.matrix @ x <= self.limit))

    def quadratic_step(self, x, hessian, gradient):
        scale = 1 / np.sqrt(hessian.diagonal())
        scaled_hessian = scale[:, None] * hessian * scale
        scaled_gradient = scale * gradient
        scaled_matrix = self.matrix * scale
        remaining = self.limit - self.matrix @ x

        def cost(z):
            jac = scaled_hessian @ z + scaled_gradient
            return 0.5 * z @ (jac + scaled_gradient), jac

        result = minimize(cost, np.zeros_like(x), jac=True, method="SLSQP",
                          bounds=list(zip((self.lower - x) / scale, (self.upper - x) / scale)),
                          constraints=[{"type": "ineq",
                                        "fun": lambda z: remaining - scaled_matrix @ z,
                                        "jac": lambda z: -scaled_matrix}],
                          options={"ftol": 1e-9, "maxiter": 50})
        return np.clip(x + scale * result.x, self.lower, self.upper) - x


def _refine(capture, limits, x, iterations):
    damping = 0.03
    cost, gradient, hessian = capture.evaluate(x)
    for _ in range(iterations):
        damped = hessian + np.diag(damping * np.maximum(hessian.diagonal(), 1))
        step = -cho_solve(cho_factor(damped), gradient)
        if not limits.feasible(x + step):
            step = limits.quadratic_step(x, damped, gradient)
        if np.max(np.abs(step)) < 2e-5:
            break
        trial_cost = capture.evaluate(x + step, derivatives=False)[0]
        if trial_cost < cost:
            x = x + step
            improvement = cost - trial_cost
            damping = max(1e-5, damping * 0.35)
            if improvement < 1e-5:
                break
            cost, gradient, hessian = capture.evaluate(x)
        else:
            damping *= 8
    return x


def _voltage_envelope(c, d, w, a, b, resolution, settings, leads=None):
    """Bound voltages over challenge and phase intervals for unseen clocks."""
    slow, fast = np.array([45, 105]) * (2 * np.pi / (60 * FS))
    cell = slow / resolution
    left = -100 * fast
    phases = left + cell * (0.5 + np.arange(int(np.ceil((199 * fast - left) / cell))))
    challenges = (2 * np.arange(settings) + 1) / settings - 1
    center = c + challenges[:, None] * d
    offset = (phases[None, :, None] - center[:, None, :] + np.pi) % (2 * np.pi) - np.pi
    radius = cell / 2 + np.abs(d) / settings
    lower, upper = offset - radius, offset + radius

    def force(delta):
        return -delta * np.exp(-0.5 * (delta / w)**2)

    at_lower, at_upper = force(lower), force(upper)
    low, high = np.minimum(at_lower, at_upper), np.maximum(at_lower, at_upper)
    peak = w * np.exp(-0.5)
    low = np.where((lower <= w) & (w <= upper), -peak, low)
    high = np.where((lower <= -w) & (-w <= upper), peak, high)
    wraps = (lower < -np.pi) | (upper > np.pi)
    wrap_bound = -force(np.pi - 2 * radius)
    low = np.where(wraps, np.minimum(low, -wrap_bound), low)
    high = np.where(wraps, np.maximum(high, wrap_bound), high)

    projector = M if leads is None else M[leads]
    projected_a, projected_b = projector @ a, projector @ b
    coefficient = projected_a + challenges[:, None, None] * projected_b
    positive = np.maximum(coefficient, 0).swapaxes(1, 2)
    negative = np.minimum(coefficient, 0).swapaxes(1, 2)
    variation = np.maximum(-low, high) @ (np.abs(projected_b.T) / settings)
    force_upper = high @ positive + low @ negative + variation
    force_lower = low @ positive + high @ negative - variation
    increment = np.concatenate((force_upper, -force_lower), axis=2).transpose(1, 0, 2) / FS

    # Propagate interval bounds only through phase cells reachable at this
    # sample index, using the exact one-step instrument decay.
    minimum = int(np.ceil(slow / cell - 1 - 1e-12))
    maximum = int(np.floor(fast / cell + 1 + 1e-12))
    span = maximum - minimum + 1
    envelope = np.zeros(increment.shape[-1])
    for sample in range(300):
        time = sample - 100
        phase_min = min(time * fast, time * slow)
        phase_max = max(time * fast, time * slow)
        start = max(0, int(np.floor((phase_min - left) / cell - 1e-10)))
        stop = min(len(phases), 1 + int(np.floor((phase_max - left) / cell + 1e-10)))
        if sample == 0:
            state = np.zeros_like(increment[start:stop])
        else:
            base = start - maximum
            past = np.full((stop - start + span - 1, *increment.shape[1:]), -np.inf)
            lo = max(base, prev_start)
            hi = min(stop - minimum, prev_start + len(state))
            if lo < hi:
                past[lo - base:hi - base] = state[lo - prev_start:hi - prev_start]
            state = maximum_filter1d(past, size=span, axis=0, origin=(span - 1) // 2,
                                     mode="constant", cval=-np.inf)[span - 1:]
        envelope = np.maximum(envelope, state.max(axis=(0, 1)))
        state = (1 - 1 / FS) * state + increment[start:stop]
        prev_start = start
    above, below = np.split(envelope, 2)
    return np.maximum(above, below)

def _limit_voltage(c, d, w, a, b):
    if not np.any(a) and not np.any(b):
        return a, b
    envelope = _voltage_envelope(c, d, w, a, b, resolution=4, settings=12)
    if np.max(envelope) > 5:
        active = envelope > 5
        fine = _voltage_envelope(c, d, w, a, b, resolution=12, settings=36, leads=active)
        envelope[active] = np.minimum(envelope[active], fine)
    scale = np.minimum(1, (5 - 1e-9) / np.maximum(envelope, 1e-12))
    source_scale = np.r_[np.full(2, scale[:6].min()), scale[6:]]
    return a * source_scale[:, None], b * source_scale[:, None]


def fit(data):
    """Fit shared landmark geometry, jitter and challenge-dependent drives."""
    capture = _Capture(data)
    limits = _GeometryLimits(capture)
    x = capture.initial_geometry()
    if not limits.feasible(x):
        x = limits.quadratic_step(np.zeros_like(x), np.eye(len(x)), -x)

    nominal = np.zeros_like(x)
    if not limits.feasible(nominal):
        nominal = limits.quadratic_step(nominal, np.eye(len(x)), nominal)
    x = _refine(capture, limits, x, 9)
    capture.reweight(x, detect_motion=True, cutoff=4.0, power=1)
    x = _refine(capture, limits, x, 10)
    alternate = _refine(capture, limits, nominal, 14)
    if capture.evaluate(alternate, derivatives=False)[0] < capture.evaluate(x, derivatives=False)[0]:
        x = alternate
    for iterations, cutoff in [(9, 4.0), (7, 4.5)]:
        capture.reweight(x, detect_motion=True, cutoff=cutoff, power=2)
        x = _refine(capture, limits, x, iterations)
    capture.reweight(x, detect_motion=False, cutoff=4.5, power=2)
    capture.stabilize_slopes(x)
    x = _refine(capture, limits, x, 5)

    c, d, w, _ = capture.parameters(x)
    excess = max(np.max(np.abs(c) + np.abs(d)) - 2.95,
                 0.04 - np.min(np.diff(c) - np.abs(np.diff(d))))
    if excess >= 0:
        # Guard against a constrained step landing outside by solver tolerance.
        fraction = (excess + 1e-10) / (excess + 0.71)
        c = (1 - fraction) * c + fraction * np.linspace(-1.5, 1.5, 5)
        d = (1 - fraction) * d
    _, endpoints, _, _ = capture.evaluate(x, derivatives=False)
    low, high = endpoints.reshape(8, 5, 2).transpose(2, 0, 1)
    w = np.clip(w, 0.035, 0.50)
    a, b = (high + low) / 2, (high - low) / 2
    return c, d, w, *_limit_voltage(c, d, w, a, b)

"""Magnitude-only commissioning and causal estimation of pad loading."""

import numpy as np
from scipy.linalg import cholesky, cho_factor, cho_solve, helmert
from scipy.special import log_ndtr, logsumexp, ndtr

_DELAY_BASIS = helmert(16).T
_STATE_BASIS = np.zeros((32, 31))
_STATE_BASIS[:16, :15] = _DELAY_BASIS
_STATE_BASIS[16:, 15:] = np.eye(16)
_LOW = np.repeat([-7.0, -1.5], 16)
_HIGH = np.repeat([7.0, 0.95], 16)


def sector_response(frequency, delay, log_tx):
    return np.exp(frequency[:, None] * (2j * np.pi * delay + log_tx / 0.4))


def _magnitude(terms):
    total = terms.sum(axis=-1)
    magnitude = np.abs(total)
    direction = total.conj() / np.maximum(magnitude, 1e-12)
    return magnitude, terms * direction[..., None]


def _pressure(codes, frequency, state):
    shape = (len(frequency),) + (1,) * (codes.ndim - 2) + (16,)
    terms = codes * sector_response(frequency, state[:16], state[16:]).reshape(shape)
    return _magnitude(terms)


def _pressure_jacobian(aligned, frequency):
    band = frequency.reshape((len(frequency),) + (1,) * (aligned.ndim - 1))
    return np.concatenate((-2 * np.pi * band * aligned.imag, band * aligned.real / 0.4), axis=-1)


def _solve(matrix, rhs):
    return cho_solve(cho_factor(matrix, check_finite=False), rhs, check_finite=False)


def _pilot_statistics(residual, sigma):
    # The good component is a Gaussian; each of the two impulse signs is uniform
    # on its interval before convolution with the same Gaussian.
    distance = np.abs(residual)
    normal = 0.91 * np.exp(-0.5 * (residual / sigma) ** 2)
    impulse = 0.45 * sigma * np.sqrt(2 * np.pi) * (
        ndtr((distance - 0.04) / sigma) - ndtr((distance - 0.14) / sigma)
        + ndtr((-distance - 0.04) / sigma) - ndtr((-distance - 0.14) / sigma)
    )
    density = np.maximum(normal + impulse, 1e-250)
    return -2 * np.log(density), normal / density


def _impulse_derivatives(residual, sigma, lower):
    """Local derivatives of the convolved uniform density at its nearest edge."""
    magnitude = np.abs(residual)
    upper_edge = magnitude > (lower + 0.14) / 2
    distance = np.where(upper_edge, 0.14 - magnitude, magnitude - lower) / sigma
    ratio = np.exp(-0.5 * distance ** 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(distance))
    curvature = np.clip(ratio * (ratio + distance), 1e-14, 1)
    direction = np.where(upper_edge, 1, -1) * np.sign(residual)
    return direction * ratio, curvature


def _band_fit(codes, readings, sigma, initial, amplitude_scale):
    """Refine one band's complex response before aligning the phase gauges."""
    phase = np.angle(initial)
    amplitude = np.log(np.maximum(np.abs(initial), 0.25))
    phase -= phase.mean()
    parameters = np.r_[_DELAY_BASIS.T @ phase, amplitude]
    identity = np.eye(31)

    def evaluate(x, scale, jacobian=False):
        gain = np.exp(x[15:] + 1j * (_DELAY_BASIS @ x[:15]))
        pressure, aligned = _magnitude(codes * gain)
        residual = readings - pressure
        if scale:
            relative = (residual / scale) ** 2
            cost = np.log1p(relative).sum() * (scale / sigma) ** 2
            weight = 1 / (1 + relative)
        else:
            loss, weight = _pilot_statistics(residual, sigma)
            cost = loss.sum()
        if not jacobian:
            return cost
        jac = np.column_stack((-aligned.imag @ _DELAY_BASIS, aligned.real))
        return cost, residual, weight, jac

    for scale, iterations in (
        (max(3 * sigma, 0.22 * amplitude_scale), 14),
        (max(1.9 * sigma, 0.07 * amplitude_scale), 9),
        (0, 10),
    ):
        for _ in range(iterations):
            cost, residual, weight, jac = evaluate(parameters, scale, True)
            weighted = jac.T * weight
            info = weighted @ jac
            step = _solve(info + (1e-7 + 0.002 * np.trace(info) / 31) * identity, weighted @ residual)
            step /= max(1, np.max(np.abs(step)) / 0.8)
            for factor in (1, 0.5, 0.25, 0.125):
                trial = parameters + factor * step
                trial[15:] = np.clip(trial[15:], -1.15, 0.75)
                if evaluate(trial, scale) < cost - 1e-9:
                    parameters = trial
                    break
            else:
                break
            if np.max(np.abs(factor * step)) < 2e-5:
                break
    cost = evaluate(parameters, 0)
    return cost, np.exp(parameters[15:] + 1j * (_DELAY_BASIS @ parameters[:15]))


def _spectral_guess(codes, readings, power, method):
    """Estimate the leading rank-one component of the intensity observations."""
    energy = np.sum(np.abs(codes) ** 2, axis=1)
    scale = np.maximum(energy, 1e-12)
    intensity = np.maximum(readings, 0) ** 2 / scale
    if method == 0:
        ceiling = np.quantile(intensity, 0.92)
        weights = np.minimum(intensity, ceiling)
    else:
        ceiling = np.quantile(intensity, 0.86)
        weights = 1 - ceiling * 0.42 / np.maximum(intensity, ceiling * 0.15 + 1e-10)
        weights[intensity > np.quantile(intensity, 0.975)] = 0
    sensing = codes / np.sqrt(scale[:, None])
    gram = sensing.conj().T @ sensing
    ridge = np.trace(gram).real * 0.002 / 16
    values, vectors = np.linalg.eigh(gram + (ridge + 1e-12) * np.eye(16))
    whiten = (vectors / np.sqrt(values)) @ vectors.conj().T
    spectral = sensing.conj().T @ (weights[:, None] * sensing)
    _, vectors = np.linalg.eigh(whiten @ spectral @ whiten)
    direction = whiten @ vectors[:, -1]
    return np.exp(1j * np.angle(direction)) * np.sqrt(np.clip(power, 0.35, 1.6))


def _initial_state(codes, readings, noise, frequency):
    gains = []
    reliability = []
    for sensing, values, sigma in zip(codes, readings, noise):
        energy = np.sum(np.abs(sensing) ** 2, axis=1)
        amplitude_scale = np.sqrt(np.mean(energy))
        ratios = np.maximum(values, 0) ** 2 / np.maximum(energy, 1e-12)
        power = np.median(ratios) / np.log(2)
        guess = _spectral_guess(sensing, values, power, 0)
        cost, gain = _band_fit(sensing, values, sigma, guess, amplitude_scale)
        if cost > 2.4 * len(values):
            for alternate in (_spectral_guess(sensing, values, power, 1), np.ones(16)):
                other_cost, other_gain = _band_fit(sensing, values, sigma, alternate, amplitude_scale)
                if other_cost < cost:
                    cost, gain = other_cost, other_gain
        pressure, aligned = _magnitude(sensing * gain)
        _, weight = _pilot_statistics(values - pressure, sigma)
        information = (aligned.imag.T * weight) @ aligned.imag / sigma ** 2
        phase_cov = _DELAY_BASIS @ _solve(
            _DELAY_BASIS.T @ information @ _DELAY_BASIS + 1e-5 * np.eye(15),
            _DELAY_BASIS.T,
        )
        gains.append(gain)
        reliability.append(phase_cov * max(1, cost / (2.4 * len(values))))

    gains = np.asarray(gains)
    covariance = np.asarray(reliability)
    variance = np.diagonal(covariance, axis1=1, axis2=2)
    omega = 2 * np.pi * frequency
    grid = np.linspace(-6.7, 6.7, 671)
    phase_grid = np.exp(1j * omega[:, None] * grid)
    best_cost = np.inf
    log_tx = np.average(np.log(np.abs(gains)) * (0.4 / frequency[:, None]), axis=0,
                        weights=1 / np.maximum(variance, 1e-6))
    log_tx = np.clip(log_tx, -0.62, 0.38)
    for reference in np.argsort(np.sum(variance, axis=0))[:5]:
        target = gains * gains[:, reference, None].conj()
        target /= np.maximum(np.abs(target), 1e-12)
        relative_variance = variance + variance[:, reference, None] - 2 * covariance[:, reference]
        weight = 1 / np.maximum(relative_variance, 1e-6)
        matches = np.einsum("bg,bs->gs", phase_grid, (weight * target).conj()).real
        delays = grid[np.argmax(matches, axis=0)]
        delays -= delays.mean()
        state = np.r_[delays, log_tx]
        pressure, _ = _pressure(codes, frequency, state)
        loss, _ = _pilot_statistics(readings - pressure, noise[:, None])
        cost = loss.sum()
        if cost < best_cost:
            best_cost, initial = cost, state
    return initial


class ShiftedReadings:
    """Profile the baseline for each circular shift and adjacent outlier pair."""

    def __init__(self, readings, sigma, slope, limits):
        self.readings = readings
        self.sigma = sigma
        self.slope = slope
        self.limits = limits
        size = len(slope)
        indices = np.arange(size)
        self.rotations = (indices[:, None] + indices) % size
        self.next = (indices + 1) % size
        self.keep = np.ones((size, size), dtype=bool)
        self.keep[indices, indices] = False
        self.keep[indices, self.next] = False
        self.count = size - 2
        self.sum_slope = -slope - slope[self.next]
        self.sum_slope_sq = slope @ slope - slope ** 2 - slope[self.next] ** 2
        self.determinant = self.count * self.sum_slope_sq - self.sum_slope ** 2

    def hypotheses(self, predicted):
        delta = self.readings[..., None, :] - predicted[..., self.rotations]
        total = delta.sum(axis=-1, keepdims=True) - delta - delta[..., self.next]
        squared = (delta ** 2).sum(axis=-1, keepdims=True) - delta ** 2 - delta[..., self.next] ** 2
        moment = ((delta * self.slope).sum(axis=-1, keepdims=True)
                  - delta * self.slope - (delta * self.slope)[..., self.next])
        offset = (self.sum_slope_sq * total - self.sum_slope * moment) / self.determinant
        slope = (self.count * moment - self.sum_slope * total) / self.determinant
        umax, rmax = self.limits

        # If both unconstrained coordinates violate the box, check both edges.
        def edge_cost(u, r):
            return (squared - 2 * (u * total + r * moment) + self.count * u ** 2
                    + 2 * self.sum_slope * u * r + self.sum_slope_sq * r ** 2)

        u_edge = np.clip(offset, -umax, umax)
        r_on_u = np.clip((moment - self.sum_slope * u_edge) / self.sum_slope_sq, -rmax, rmax)
        r_edge = np.clip(slope, -rmax, rmax)
        u_on_r = np.clip((total - self.sum_slope * r_edge) / self.count, -umax, umax)
        outside_u = np.abs(offset) > umax
        outside_r = np.abs(slope) > rmax
        use_u = outside_u & (~outside_r | (edge_cost(u_edge, r_on_u) <= edge_cost(u_on_r, r_edge)))
        offset = np.where(use_u, u_edge, np.where(outside_r, u_on_r, offset))
        slope = np.where(use_u, r_on_u, np.where(outside_r, r_edge, slope))
        error = np.maximum(edge_cost(offset, slope), 0) / self.sigma[..., None, None] ** 2
        impulse1 = np.abs(delta - offset - self.slope * slope)
        impulse2 = np.abs(delta[..., self.next] - offset - self.slope[self.next] * slope)
        sigma = self.sigma[..., None, None]
        for impulse in (impulse1, impulse2):
            mass = ndtr((impulse - 0.045) / sigma) - ndtr((impulse - 0.14) / sigma)
            mass += ndtr((-impulse - 0.045) / sigma) - ndtr((-impulse - 0.14) / sigma)
            distance = np.maximum(np.maximum(0.045 - impulse, impulse - 0.14), 0) / sigma
            log_mass = np.log(np.maximum(mass, 1e-250))
            tail = distance > 7
            log_mass[tail] = log_ndtr(-distance[tail])
            error -= 2 * log_mass
        return error, offset, slope

    def linearize(self, predicted, jacobian=None):
        error, offset, slope = self.hypotheses(predicted)
        shape = self.readings.shape[:-1]
        size = self.readings.shape[-1]
        flat = error.reshape(*shape, size ** 2)
        likelihood = logsumexp(-0.5 * flat, axis=-1)
        cost = -2 * likelihood.sum()
        if jacobian is None:
            return cost

        # Marginalize the nearby discrete modes. Retain 4 terms per trace for
        # the derivatives, which avoids materializing a Jacobian for every slip.
        selected = np.argpartition(flat, 3, axis=-1)[..., :4]
        selected_error = np.take_along_axis(flat, selected, axis=-1)
        weight = np.exp(-0.5 * selected_error - likelihood[..., None])
        shifts, pairs = np.divmod(selected, size)
        order = self.rotations[shifts]
        pred = np.take_along_axis(predicted[..., None, :], order, axis=-1)
        jac = np.take_along_axis(jacobian[..., None, :, :], order[..., None], axis=-2)
        u = np.take_along_axis(offset.reshape(*shape, -1), selected, axis=-1)
        r = np.take_along_axis(slope.reshape(*shape, -1), selected, axis=-1)
        keep = self.keep[pairs]
        residual = (self.readings[..., None, :] - pred - u[..., None] - r[..., None] * self.slope)
        # Eliminate the two linear nuisance derivatives by projection onto the
        # retained slots. A coefficient at a hard limit has no local derivative.
        value = keep[..., None] * jac
        total = value.sum(axis=-2)
        moment = (value * self.slope[:, None]).sum(axis=-2)
        sum_slope = self.sum_slope[pairs][..., None]
        sum_sq = self.sum_slope_sq[pairs][..., None]
        det = self.determinant[pairs][..., None]
        free_u = (np.abs(u) < self.limits[0])[..., None]
        free_r = (np.abs(r) < self.limits[1])[..., None]
        du = np.where(free_u, np.where(free_r, (sum_sq * total - sum_slope * moment) / det,
                                       total / self.count), 0)
        dr = np.where(free_r, np.where(free_u, (self.count * moment - sum_slope * total) / det,
                                       moment / sum_sq), 0)
        # Near an impulse-magnitude limit, include the slope and curvature of
        # its Gaussian-convolved uniform density. Inside the interval these
        # derivatives quickly go to zero.
        sigma = self.sigma[..., None, None]
        impulse_step, curvature = _impulse_derivatives(residual, sigma, 0.045)
        norm = np.sqrt(weight)[..., None] / sigma
        effective = jac - du[..., None, :] - self.slope[:, None] * dr[..., None, :]
        weighted_residual = np.where(keep, residual / sigma, impulse_step / np.sqrt(curvature))
        weighted_jac = effective * (norm * np.where(keep, 1, np.sqrt(curvature)))[..., None]
        return cost, (weighted_residual * np.sqrt(weight)[..., None]).ravel(), weighted_jac.reshape(-1, jac.shape[-1])


def _refine(initial, objective, iterations, step_limit, damping):
    x = initial
    cost, residual, jac = objective(x, True)
    identity = np.eye(x.size)
    for _ in range(iterations):
        information = jac.T @ jac
        step = _solve(information + damping * identity, jac.T @ residual)
        step /= max(1, np.max(np.abs(step)) / step_limit)
        if np.max(np.abs(step)) < 1e-6:
            break
        for factor in (1, 0.5, 0.25, 0.125):
            trial = x + factor * step
            if objective(trial, False) < cost - 1e-8:
                x = trial
                cost, residual, jac = objective(x, True)
                break
        else:
            break
        if np.max(np.abs(factor * step)) < 1e-5:
            break
    return x, cost, jac


def _recover_aliases(state, codes, readings, noise, frequency):
    """Revisit the full delay range by sector if the joint pilot fit is poor."""
    state = state.copy()
    gain = sector_response(frequency, state[:16], state[16:])
    terms = codes * gain[:, None, :]
    total = terms.sum(axis=-1)
    for sector in np.argsort(np.sum(np.abs(terms) ** 2, axis=(0, 1)))[::-1]:
        others = np.delete(state[:16], sector)
        lower = others.max() - 6.7
        upper = others.min() + 6.7
        if lower > upper:
            lower, upper = -6.7, 6.7
        grid = np.r_[np.linspace(lower, upper, 241), state[sector]]
        old = terms[..., sector].copy()
        partial = total - old
        phase = np.exp(2j * np.pi * frequency[:, None] * (grid - state[sector]))
        pressure = np.abs(partial[..., None] + old[..., None] * phase[:, None, :])
        loss, _ = _pilot_statistics(readings[..., None] - pressure, noise[:, None, None])
        best = np.argmin(loss.sum(axis=(0, 1)))
        state[sector] = grid[best]
        terms[..., sector] *= phase[:, best, None]
        total = partial + terms[..., sector]
    state[:16] -= state[:16].mean()
    return state


def _commission(case, kernel):
    frequency = case["hz"] / 1e6
    bands = np.arange(3)[:, None]
    pilots = case["pilot"] * kernel[bands, case["pv"]]
    bursts = case["burst"] * kernel[bands, case["bv"]][..., None, :]
    coarse, ps = case["coarse"], case["ps"]
    fine = ShiftedReadings(case["fine"], case["fs"][:, None], np.arange(7) - 3, (0.03, 0.01))
    initial = _initial_state(pilots, coarse, ps, frequency)
    bound_scale = 0.003

    def pilot_objective(x, derivative, burst_weight=0):
        state = _STATE_BASIS @ x
        predicted, aligned = _pressure(pilots, frequency, state)
        residual = coarse - predicted
        loss, weight = _pilot_statistics(residual, ps[:, None])
        cost = loss.sum()
        if derivative:
            sigma = ps[:, None]
            impulse_step, curvature = _impulse_derivatives(residual, sigma, 0.04)
            scale = np.sqrt(weight + (1 - weight) * curvature)
            score = weight * residual / sigma + (1 - weight) * impulse_step
            jac = _pressure_jacobian(aligned, frequency) @ _STATE_BASIS
            jac = (jac * (scale / sigma)[..., None]).reshape(-1, 31)
            residual = (score / scale).ravel()
        if burst_weight:
            predicted, aligned = _pressure(bursts, frequency, state)
            if derivative:
                burst_jac = _pressure_jacobian(aligned, frequency) @ _STATE_BASIS
                burst_cost, extra_residual, extra_jac = fine.linearize(predicted, burst_jac)
                jac = np.concatenate((jac, np.sqrt(burst_weight) * extra_jac))
                residual = np.r_[residual, np.sqrt(burst_weight) * extra_residual]
            else:
                burst_cost = fine.linearize(predicted)
            cost += burst_weight * burst_cost
            log_tx = state[16:]
            amplitude_violation = log_tx - np.clip(log_tx, -0.62, 0.38)
            delay_min = np.argmin(state[:16])
            delay_max = np.argmax(state[:16])
            span_violation = max(state[delay_max] - state[delay_min] - 6.7, 0)
            violation = np.r_[amplitude_violation, span_violation] / bound_scale
            cost += violation @ violation
            if derivative:
                span_derivative = _STATE_BASIS[delay_max] - _STATE_BASIS[delay_min]
                bound_jac = np.vstack((_STATE_BASIS[16:], span_derivative))
                jac = np.vstack((jac, bound_jac * ((violation != 0) / bound_scale)[:, None]))
                residual = np.r_[residual, -violation]
        if derivative:
            return cost, residual, jac
        return cost

    x, cost, _ = _refine(_STATE_BASIS.T @ initial, pilot_objective, 14, 0.35, 0.5)
    if cost > 2.5 * coarse.size:
        for _ in range(2):
            recovered = _recover_aliases(_STATE_BASIS @ x, pilots, coarse, ps, frequency)
            trial, trial_cost, _ = _refine(_STATE_BASIS.T @ recovered, pilot_objective, 16, 0.35, 0.5)
            if trial_cost >= cost:
                break
            x, cost = trial, trial_cost
            if cost < 2.5 * coarse.size:
                break

    def joint(x, derivative):
        return pilot_objective(x, derivative, burst_weight=1)

    x, _, jac = _refine(x, joint, 12, 0.25, 0.5)
    covariance = _solve(jac.T @ jac + 1e-3 * np.eye(31), np.eye(31))
    return x, covariance


class Monitor:
    """Pressure and detector model for one commanded monitor scan."""

    def __init__(self, case, kernel, response):
        self.frequency = case["hz"] / 1e6
        self.codes = case["monitor"] * kernel[np.arange(3), case["mv"]][:, None, :]
        self.fraction = case["fraction"][:, None]
        self.rho = float(case["rho"])
        self.beta = float(case["beta"])
        self.sd = float(case["sd"])
        self.transition = np.eye(47)
        self.transition[31:39, 31:39] *= self.rho
        self.transition[39:, 39:] *= self.beta
        self.transition[39:, 31:39] = (1 - self.beta) * self.rho * np.eye(8)
        self.innovation = np.concatenate((np.zeros((31, 8)), np.eye(8), (1 - self.beta) * np.eye(8)))
        self.state_map = np.column_stack((_STATE_BASIS, response))
        n = len(self.fraction)
        lag = float(case["lag"])
        distance = np.arange(n)[:, None] - np.arange(n)
        self.detector = (1 - lag) * lag ** np.maximum(distance, 0) * (distance >= 0)
        self.record = ShiftedReadings(case["trace"], case["ms"], np.linspace(-1, 1, n), (0.024, 0.019))

    def scan(self, previous, current, previous_root=None, current_root=None):
        state = previous + self.fraction * (current - previous)
        gain = np.exp(self.frequency[:, None, None] *
                      (2j * np.pi * state[None, :, :16] + state[None, :, 16:] / 0.4))
        pressure, aligned = _magnitude(self.codes * gain)
        predicted = pressure @ self.detector.T
        if previous_root is None:
            return self.record.linearize(predicted)
        raw = _pressure_jacobian(aligned, self.frequency)
        jacobian = ((raw @ previous_root) * (1 - self.fraction)
                    + (raw @ current_root) * self.fraction)
        return self.record.linearize(predicted, self.detector @ jacobian)


class Calibration:
    """Gaussian filter conditioned on the inferred discrete load shocks."""

    def __init__(self, case, kernel):
        state, covariance = _commission(case, kernel)
        self.mean = np.r_[state, np.zeros(16)]
        self.root = np.zeros((47, 47))
        self.root[:31, :31] = cholesky(covariance, lower=True)
        self.response = case["response"]

    def endpoint(self):
        state = _STATE_BASIS @ self.mean[:31] + self.response @ self.mean[31:]
        delay = state[:16] - state[:16].mean()
        if np.max(np.abs(delay)) > 7:
            lower, upper = delay.min() - 7, delay.max() + 7
            for _ in range(55):
                mid = (lower + upper) * 0.5
                if np.clip(delay - mid, -7, 7).sum() > 0:
                    lower = mid
                else:
                    upper = mid
            delay = np.clip(delay - (lower + upper) * 0.5, -7, 7)
        return delay, np.clip(state[16:], -1.5, 0.95)

    def update(self, case, kernel):
        monitor = Monitor(case, kernel, self.response)
        previous = monitor.state_map @ self.mean
        mean = monitor.transition @ self.mean
        root = np.column_stack((monitor.transition @ self.root, monitor.sd * monitor.innovation))
        before_root = np.column_stack((monitor.state_map @ self.root, np.zeros((32, 8))))
        after_root = monitor.state_map @ root
        jumps = np.vstack((np.zeros(8), case["shocks"]))
        centers = mean + jumps @ monitor.innovation.T
        endpoints = centers @ monitor.state_map.T
        prior = -2 * np.log(np.r_[0.55, np.full(8, 0.45 / 8)])
        dimension = root.shape[1]
        identity = np.eye(dimension)
        zero = np.zeros(dimension)
        # A soft barrier permits uncertainty near the hardware limits and
        # penalizes jump hypotheses that would require a rejected load draw.
        limit_scale = np.maximum(0.003, 0.3 * np.linalg.norm(after_root, axis=1))

        def objective(center, x, derivative):
            start = previous + before_root @ x
            stop = center + after_root @ x
            violation = ((stop - np.clip(stop, _LOW, _HIGH)) / limit_scale)
            prior_cost = x @ x + violation @ violation
            if not derivative:
                return monitor.scan(start, stop) + prior_cost
            cost, residual, jac = monitor.scan(start, stop, before_root, after_root)
            bound_jac = after_root * ((violation != 0) / limit_scale)[:, None]
            return cost + prior_cost, np.r_[residual, -x, -violation], np.vstack((jac, identity, bound_jac))

        ranking = []
        for index, center in enumerate(endpoints):
            cost, residual, jac = objective(center, zero, True)
            step = _solve(jac.T @ jac, jac.T @ residual)
            adjusted_cost = objective(center, step, False)
            if adjusted_cost >= cost:
                step *= 0.35
                adjusted_cost = objective(center, step, False)
            ranking.append((min(cost, adjusted_cost) + prior[index], index, step if adjusted_cost < cost else zero))

        hypotheses = []
        ranked = sorted(ranking)
        for rank, (score, index, guess) in enumerate(ranked):
            if rank >= 4 or (rank >= 2 and score > ranked[0][0] + 32):
                break
            center = endpoints[index]

            def fit(x, derivative):
                return objective(center, x, derivative)

            x, cost, jac = _refine(guess, fit, 9, 2.7, 0.015)
            factor = cho_factor(jac.T @ jac, check_finite=False)
            evidence = cost + prior[index] + 2 * np.log(np.diag(factor[0])).sum()
            filtered = centers[index] + root @ x
            covariance = root @ cho_solve(factor, root.T, check_finite=False)
            hypotheses.append((evidence, filtered, covariance))

        # Moment-match jump hypotheses with appreciable posterior mass.
        scores = np.array([item[0] for item in hypotheses])
        weights = np.exp(-0.5 * (scores - scores.min()))
        weights /= weights.sum()
        self.mean = sum(weight * item[1] for weight, item in zip(weights, hypotheses))
        covariance = np.zeros((47, 47))
        for weight, (_, value, local) in zip(weights, hypotheses):
            difference = value - self.mean
            covariance += weight * (local + np.outer(difference, difference))
        self.root = cholesky((covariance + covariance.T) * 0.5 + 1e-13 * np.eye(47), lower=True)

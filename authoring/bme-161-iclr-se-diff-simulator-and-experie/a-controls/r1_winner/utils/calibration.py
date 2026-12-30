"""Causal estimation of the paced source from the recorder traces."""
from itertools import permutations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import median_filter
from scipy.signal import lfilter

from .plant import FS, M


_STATE = 95
_POLE = 95
_JITTER = 96
_SIZE = 104
_TRIANGLE = np.tril_indices(_STATE)


def _whiten(trace, rho):
    out = np.empty_like(trace)
    out[..., 0] = np.sqrt(1 - rho**2) * trace[..., 0]
    out[..., 1:] = trace[..., 1:] - rho * trace[..., :-1]
    return out


class _Capture:
    def __init__(self, data):
        order = np.argsort(data["u"])
        self.u = data["u"][order]
        self.phase = data["phase"][order, :-1]
        self.center = data["center"]
        self.width = data["width"]
        self.hp = data["hp"]
        self.rho = data["rho"]
        self.beat, lead = np.nonzero(np.isfinite(data["y"][order, :, 0]))
        rows = order[self.beat]
        self.sigma = data["sigma"][rows, lead]
        self.y = _whiten(data["y"][rows, lead], self.rho) / self.sigma[:, None]
        self.jitter_basis = np.linalg.qr(
            np.column_stack((np.ones_like(self.u), self.u)), mode="complete"
        )[0][:, 2:]

        settings = self.u[self.beat]
        lead_map = M[lead]
        landmarks = np.arange(5)
        self.mapping = np.zeros((len(lead), 16, _SIZE))
        for source in range(8):
            self.mapping[:, landmarks, 5 * source + landmarks] = lead_map[:, source, None]
            self.mapping[:, landmarks, 40 + 5 * source + landmarks] = (
                lead_map[:, source, None] * settings[:, None]
            )
        self.mapping[:, 5 + landmarks, 80 + landmarks] = self.width
        self.mapping[:, 5 + landmarks, 85 + landmarks] = (
            settings[:, None] * self.width
        )
        self.mapping[:, 5:10, _JITTER:] = self.jitter_basis[self.beat, None, :]
        self.mapping[:, 10 + landmarks, 90 + landmarks] = self.width
        self.mapping[:, 15, _POLE] = 1

        samples = np.arange(self.y.shape[-1])
        baseline = np.stack((np.ones_like(samples), (samples - 150) / 150))
        self.baseline = _whiten(baseline, self.rho).T
        step = _whiten((samples[None, :] >= samples[:, None]).astype(float), self.rho)
        self.steps = step
        basis = np.linalg.qr(self.baseline)[0]
        step = step - (step @ basis) @ basis.T
        self.steps_norm = np.linalg.norm(step, axis=1)
        self.steps_norm[0] = np.inf

    def set_motion(self, model=None):
        """Profile out the baseline and detected steps, omitting burst innovations."""
        if model is None:
            residual = self.y - median_filter(self.y, size=(1, 11), mode="nearest")
        else:
            residual = self.y - model
            basis = np.linalg.qr(self.baseline)[0]
            residual = residual - (residual @ basis) @ basis.T

        tail = np.cumsum(residual[:, ::-1], axis=1)[:, ::-1]
        dot = self.rho * residual + (1 - self.rho) * tail
        scores = np.abs(dot) / self.steps_norm
        amplitude = dot / self.steps_norm**2
        minimum = 0.115 if model is None else 0.095
        scores[np.abs(amplitude) * self.sigma[:, None] < minimum] = 0
        scores[:, 0] = 0
        starts = np.argmax(scores, axis=1)
        indices = np.arange(len(self.beat))
        active = scores[indices, starts] > (5.5 if model is None else 4.7)

        keep = np.ones_like(self.y, dtype=bool)
        for i in np.flatnonzero(active):
            start = starts[i]
            left = max(1, start - 13)
            right = min(self.y.shape[-1], start + 15)
            segment = np.abs(residual[i, left:right]).copy()
            segment[start - left] = 0
            spikes = np.flatnonzero(segment > max(3.8, 0.038 / self.sigma[i])) + left
            if spikes.size:
                first = min(start, spikes[0])
                last = max(start, spikes[-1])
                keep[i, max(1, first - 1):last + 2] = False

        nuisance = np.empty((*self.y.shape, 3))
        nuisance[..., :2] = self.baseline
        nuisance[..., 2] = self.steps[starts]
        nuisance *= keep[..., None]
        nuisance[~active, :, 2] = 0
        nuisance[~active, 0, 2] = 1
        self.keep = keep
        self.nuisance = np.linalg.qr(nuisance)[0].transpose(0, 2, 1).copy()
        # The third QR direction is used only on traces with a step.
        self.nuisance[~active, 2] = 0
        self.target = self.project(self.y[:, None, :])[:, 0]

    def project(self, values):
        values = values * self.keep[:, None, :]
        return values - (values @ self.nuisance.transpose(0, 2, 1)) @ self.nuisance

    def kernels(self, x, derivatives):
        settings = self.u[:, None]
        c = self.center + self.width * (x[80:85] + settings * x[85:90])
        w = self.width * x[90:95]
        center = c + (self.jitter_basis @ x[_JITTER:])[:, None]
        delta = (self.phase[:, None, :] - center[..., None] + np.pi) % (2 * np.pi) - np.pi
        ratio = (delta / w[:, None])**2
        bell = (7.5 / w[:, None]**2) * np.exp(-0.5 * ratio)
        force = -delta * bell
        if derivatives:
            force = np.concatenate((force, bell * (1 - ratio),
                                    force * (ratio - 2) / w[:, None]), axis=1)
        clean = lfilter([1 / FS], [1, 1 / FS - 1], np.pad(force, ((0, 0), (0, 0), (1, 0))))
        pole = x[_POLE]
        low = lfilter([1 - pole], [1, -pole], clean)
        if derivatives:
            old_low = np.pad(low[:, :5, :-1], ((0, 0), (0, 0), (1, 0)))
            dp = lfilter([1], [1, -pole], old_low - clean[:, :5])
            low = np.concatenate((low, dp), axis=1)
        filtered = lfilter([1, -1], [1, -self.hp], low)
        return _whiten(filtered, self.rho)[self.beat] / self.sigma[:, None, None]

    def linear_system(self, x):
        basis = self.project(self.kernels(x, False))
        mapping = self.mapping[:, :5, :80].copy()
        weighted = (basis @ basis.transpose(0, 2, 1)) @ mapping
        flat = mapping.reshape(-1, 80)
        hessian = flat.T @ weighted.reshape(-1, 80)
        gradient = flat.T @ (basis @ self.target[..., None]).ravel()
        return hessian, gradient

    def evaluate(self, x, derivatives=False, raw=False):
        basis = self.kernels(x, derivatives)
        gains = self.mapping[:, :5, :80] @ x[:80]
        prediction = (gains[:, None, :] @ basis[:, :5])[:, 0]
        if raw:
            return prediction
        residual = self.project(prediction[:, None, :])[:, 0] - self.target
        cost = np.sum(residual**2)
        if not derivatives:
            return cost

        local = np.concatenate((basis[:, :5], basis[:, 5:15] * np.tile(gains, (1, 2))[..., None],
                                gains[:, None, :] @ basis[:, 15:20]), axis=1)
        local = self.project(local)
        gram = local @ local.transpose(0, 2, 1)
        weighted = gram @ self.mapping
        flat = self.mapping.reshape(-1, _SIZE)
        hessian = flat.T @ weighted.reshape(-1, _SIZE)
        gradient = flat.T @ (local @ residual[..., None]).ravel()
        return cost, hessian, gradient


def _source_transform(order, bias):
    """Map recorder source coefficients into anatomical source coefficients."""
    terminals = np.array([[0., 0.], [1., 0.], [0., 1.]])[list(order)]
    forward = terminals[1:] - terminals[0]
    inverse = np.eye(8)
    inverse[:2, :2] = np.linalg.inv(forward)
    inverse[2:, :2] = bias
    return inverse


def _coordinates(inverse):
    transform = np.eye(_SIZE)
    coefficients = np.kron(inverse, np.eye(5))
    transform[:40, :40] = coefficients
    transform[40:80, 40:80] = coefficients
    return transform


def _initial_prior(data):
    if data["previous"] is None:
        mean = np.r_[np.zeros(90), np.ones(5)]
        deviation = np.repeat([1.0, 0.40, 0.19, 0.24, 0.095], [40, 40, 5, 5, 5])
        return mean, np.diag(deviation**2)

    c, d, w, a, b = data["previous"]
    width = data["width"]
    mean = np.r_[(a * w**2 / 7.5).ravel(), (b * w**2 / 7.5).ravel(),
                 (c - data["center"]) / width, d / width, w / width]
    memory = data["memory"]
    if memory.size == _STATE + len(_TRIANGLE[0]):
        mean = memory[:_STATE]
        covariance = np.empty((_STATE, _STATE))
        covariance[_TRIANGLE] = memory[_STATE:]
        covariance.T[_TRIANGLE] = memory[_STATE:]
    else:
        covariance = np.diag(np.repeat([.03, .055, .07, .08, .04], [40, 40, 5, 5, 5])**2)
    load = data["load"]
    covariance += load @ load.T
    covariance.flat[::_STATE + 1] += data["sd"]**2
    return mean, covariance


def _bounds(data):
    lower = np.full(_SIZE, -np.inf)
    upper = np.full(_SIZE, np.inf)
    width = data["width"]
    lower[90:95] = .035 / width
    upper[90:95] = .50 / width
    if data["epoch"] == 0:
        upper[80:90] = np.repeat([.22 - 1e-13, .28 - 1e-13], 5)
        lower[80:90] = -upper[80:90]
        lower[90:95] = np.maximum(lower[90:95], .89 + 1e-13)
        upper[90:95] = np.minimum(upper[90:95], 1.11 - 1e-13)
    lower[_POLE] = max(.22, data["dial"] - .115)
    upper[_POLE] = min(.72, data["dial"] + .115)
    return lower, upper


def _constraints(capture, bounds):
    lower, upper = bounds
    bounded = np.flatnonzero(np.isfinite(lower))
    box = np.eye(_SIZE)[bounded]
    jitter = np.zeros((len(capture.u), _SIZE))
    jitter[:, _JITTER:] = capture.jitter_basis
    endpoints = np.zeros((2, 5, _SIZE))
    landmarks = np.arange(5)
    endpoints[:, landmarks, 80 + landmarks] = capture.width
    endpoints[:, landmarks, 85 + landmarks] = np.array([-1, 1])[:, None] * capture.width
    edges = endpoints.reshape(10, _SIZE)
    gaps = -np.diff(endpoints, axis=1).reshape(8, _SIZE)
    normals = np.concatenate((box, -box, jitter, -jitter, edges, -edges, gaps))
    limits = np.r_[upper[bounded], -lower[bounded], np.full(20, .08 - 1e-13),
                   np.tile(2.95 - capture.center - 1e-13, 2),
                   np.tile(2.95 + capture.center - 1e-13, 2),
                   np.tile(np.diff(capture.center) - .04 - 1e-13, 2)]
    return normals, limits


def _step(hessian, gradient, x, constraints):
    """Solve the local quadratic subject to the physical linear constraints."""
    normals, limits = constraints
    budget = limits - normals @ x
    factor = cho_factor(hessian)
    free_step = cho_solve(factor, -gradient)
    step = free_step
    active = []
    for _ in range(30):
        violation = normals @ step - budget
        violation[active] = 0
        hit = int(np.argmax(violation))
        if violation[hit] < 5e-14:
            return step
        active.append(hit)
        dependent = False
        while active:
            rows = normals[active]
            directions = cho_solve(factor, rows.T)
            gram = rows @ directions
            try:
                multiplier = cho_solve(cho_factor(gram), rows @ free_step - budget[active])
            except np.linalg.LinAlgError:
                dependent = True
                break
            release = np.argmin(multiplier)
            if multiplier[release] >= -1e-9:
                step = free_step - directions @ multiplier
                break
            active.pop(release)
            step = free_step
        if dependent:
            break
    travel = normals @ step
    advancing = travel > 0
    fraction = np.min(budget[advancing] / travel[advancing], initial=1.)
    return max(0., fraction) * step


def _solve(capture, initial, prior, anchor, constraints, iterations):
    x = initial.copy()
    for _ in range(iterations):
        cost, hessian, gradient = capture.evaluate(x, derivatives=True)
        offset = x - anchor
        prior_gradient = prior @ offset
        cost += offset @ prior_gradient
        hessian += prior
        step = _step(hessian, gradient + prior_gradient, x, constraints)
        largest_shift = np.max(np.abs(step[80:85]) + np.abs(step[85:90]))
        fraction = min(1., .45 / max(largest_shift, 1e-10))
        for _ in range(7):
            candidate = x + fraction * step
            change = candidate - anchor
            proposed_cost = capture.evaluate(candidate) + change @ prior @ change
            if proposed_cost <= cost:
                break
            fraction *= .5
        else:
            break
        improvement = cost - proposed_cost
        x = candidate
        if improvement < 0.015:
            break
    return x


def _select(capture, data, mean, covariance, bounds, timing=None):
    lower, upper = bounds
    anchor = np.r_[mean, data["dial"], np.zeros(8)]
    precision = cho_solve(cho_factor(covariance), np.eye(_STATE))
    prior = np.diag(np.r_[np.zeros(_STATE), 1 / .073**2, np.repeat(1 / .058**2, 8)])
    prior[:_STATE, :_STATE] = (precision + precision.T) * .5
    common = np.clip(anchor, lower, upper)
    if timing is not None:
        common[80:] = timing
    hessian, gradient = capture.linear_system(common)
    orders = [(0, 1, 2)] if data["epoch"] == 0 else permutations(range(3))
    candidates = []
    for order in orders:
        inverse = _source_transform(order, data["bias"])
        transform = _coordinates(inverse)
        recorder_anchor = np.linalg.solve(transform, anchor)
        recorder_prior = transform.T @ prior @ transform
        system = hessian + recorder_prior[:80, :80]
        cross = recorder_prior[:80, 80:] @ (common[80:] - recorder_anchor[80:])
        rhs = gradient + recorder_prior[:80, :80] @ recorder_anchor[:80] - cross
        factor = cho_factor(system)
        initial = common.copy()
        initial[:80] = cho_solve(factor, rhs)
        delta = initial - recorder_anchor
        score = (initial[:80] @ (hessian @ initial[:80] - 2 * gradient)
                 + delta @ recorder_prior @ delta)
        score += 2 * np.log(np.diag(factor[0])).sum()
        candidates.append((score, initial, recorder_prior, recorder_anchor, transform))
    candidates.sort(key=lambda candidate: candidate[0])
    return candidates


def _cell_drive(c, d, w, a, b, phase, spacing, challenge):
    """Upper drive in each phase cell for each interval of challenge settings."""
    start, stop = challenge.T
    first = start[:, None] * d
    last = stop[:, None] * d
    mid = phase[None, :, None] + .5 * spacing - c - .5 * (first + last)[:, None]
    mid = (mid + np.pi) % (2 * np.pi) - np.pi
    radius = .5 * (spacing + np.abs(last - first))[:, None]
    left = mid - radius
    right = mid + radius
    wraps = (left < -np.pi) | (right > np.pi)
    wrapped_left = (left + np.pi) % (2 * np.pi) - np.pi
    wrapped_right = (right + np.pi) % (2 * np.pi) - np.pi
    fl = -wrapped_left * np.exp(-.5 * (wrapped_left / w)**2)
    fr = -wrapped_right * np.exp(-.5 * (wrapped_right / w)**2)
    tail = np.pi * np.exp(-.5 * (np.pi / w)**2)
    peak = w * np.exp(-.5)
    lo = np.where(wraps, np.minimum(np.minimum(fl, fr), -tail), np.minimum(fl, fr))
    hi = np.where(wraps, np.maximum(np.maximum(fl, fr), tail), np.maximum(fl, fr))
    lo = np.where((left <= w) & (right >= w), -peak, lo)
    hi = np.where((left <= -w) & (right >= -w), peak, hi)

    first = (a + start[:, None] * b)[:, None]
    last = (a + stop[:, None] * b)[:, None]
    coeff_lo = np.minimum(first, last)
    coeff_hi = np.maximum(first, last)
    return np.maximum(np.maximum(coeff_lo * lo, coeff_hi * lo),
                      np.maximum(coeff_lo * hi, coeff_hi * hi)).sum(axis=-1)


def _voltage_scale(c, d, w, a, b):
    """Bound clean voltage over allowed query clocks and challenges."""
    slow = 2 * np.pi * 45 / (60 * FS)
    fast = 2 * np.pi * 105 / (60 * FS)
    a = M @ a
    b = M @ b
    # A sampled half-wave has mass at most its integral divided by the
    # minimum spacing, plus its peak. At most two copies meet the crop.
    half_wave = w**2 / slow + w * np.exp(-.5)
    leads = np.flatnonzero((np.abs(a) + np.abs(b)) @ half_wave * (2 / FS) > 5)
    scale = np.ones(8)
    if not leads.size:
        return scale

    challenge = np.linspace(-1, 1, 33)
    pairs = np.column_stack((challenge[:-1], challenge[1:]))
    cases = np.tile(pairs, (2 * leads.size, 1))
    sign = np.repeat([-1, 1], leads.size * len(pairs))[:, None]
    case_leads = np.tile(np.repeat(leads, len(pairs)), 2)
    a_cases = sign * a[case_leads]
    b_cases = sign * b[case_leads]
    start = -100 * fast - 1e-12
    end = 198 * fast + 1e-12

    spacing = slow * (1 - 1e-12)
    phase = np.arange(start, end, spacing)
    suspect = []
    for batch in np.array_split(np.arange(len(cases)), (len(cases) + 63) // 64):
        cell = _cell_drive(c, d, w, a_cases[batch], b_cases[batch], phase, spacing, cases[batch])
        # One sample per cell, relaxing the maximum spacing and dropping decay.
        suspect.extend(batch[np.sum(np.maximum(cell, 0.), axis=1) > 5 * FS])
    if not suspect:
        return scale

    # Tighten the bound by allowing only feasible predecessor cells and
    # applying the actual decay. Do not relax past a negative drive region.
    spacing /= 8
    phase = np.arange(start, end, spacing)
    minimum = int(np.floor((slow - 1e-15) / spacing))
    maximum = int(np.ceil((fast + 1e-15) / spacing))
    starting = np.searchsorted(phase, -100 * slow + 1e-12, side="right")
    bound = np.full(12, 5.)
    for batch in np.array_split(suspect, (len(suspect) + 31) // 32):
        cell = _cell_drive(c, d, w, a_cases[batch], b_cases[batch],
                           phase, spacing, cases[batch]).T / FS
        voltage = np.full_like(cell, -np.inf)
        for j, force in enumerate(cell):
            previous = voltage[max(0, j - maximum):max(0, j - minimum + 1)]
            predecessor = np.max(previous, axis=0, initial=-np.inf)
            if j < starting:
                predecessor = np.maximum(predecessor, 0.)
            voltage[j] = (1 - 1 / FS) * predecessor + force
        np.maximum.at(bound, case_leads[batch], np.max(voltage, axis=0))
    limit = np.where(bound > 5, (5 - 1e-10) / bound, 1.)
    scale[:2] = np.min(limit[:6])
    scale[2:] = limit[6:]
    return scale


def _physical(x, data):
    width = data["width"]
    c = data["center"] + width * x[80:85]
    d = width * x[85:90]
    w = np.clip(width * x[90:95], .035, .50)
    gap = .04000000000001
    if np.any(np.abs(c) + np.abs(d) > 2.95) or np.any(np.diff(c) - np.abs(np.diff(d)) < gap):
        # Re-establish feasible center gaps first, then limit the challenge shifts.
        edge = 2.95 - 1e-13
        lower = np.full(5, -edge)
        upper = np.full(5, edge)
        if data["epoch"] == 0:
            radius = (.22 - 1e-13) * width
            lower = np.maximum(lower, data["center"] - radius)
            upper = np.minimum(upper, data["center"] + radius)
        ramp = gap * np.arange(5)
        lower = np.maximum.accumulate(lower - ramp)
        upper = np.minimum.accumulate((upper - ramp)[::-1])[::-1]
        c = np.maximum.accumulate(np.clip(c - ramp, lower, upper)) + ramp
        room = np.r_[edge - np.abs(c), np.diff(c) - gap]
        demand = np.abs(np.r_[d, np.diff(d)])
        active = demand > 1e-15
        d = d * np.clip(np.min(room[active] / demand[active], initial=1.), 0., 1.)

    a = x[:40].reshape(8, 5) * (7.5 / w**2)
    b = x[40:80].reshape(8, 5) * (7.5 / w**2)
    scale = np.minimum(1., 5999.99999999 / np.maximum(1e-10, np.abs(a) + np.abs(b)))
    a, b = a * scale, b * scale
    voltage_scale = _voltage_scale(c, d, w, a, b)[:, None]
    return c, d, w, a * voltage_scale, b * voltage_scale


def fit(data):
    """Fit this visit and carry its marginal physical-state covariance forward."""
    capture = _Capture(data)
    capture.set_motion()
    mean, covariance = _initial_prior(data)
    bounds = _bounds(data)
    constraints = _constraints(capture, bounds)
    candidates = _select(capture, data, mean, covariance, bounds)
    _, initial, prior, anchor, transform = candidates[0]
    first = _solve(capture, initial, prior, anchor, constraints, 7)
    capture.set_motion(capture.evaluate(first, raw=True))

    candidates = _select(capture, data, mean, covariance, bounds, first[80:])
    refined = []
    for score, initial, prior, anchor, transform in candidates:
        if score > candidates[0][0] + 80:
            break
        x = _solve(capture, initial, prior, anchor, constraints, 8)
        cost, hessian, _ = capture.evaluate(x, derivatives=True)
        factor = cho_factor(hessian + prior)
        offset = x - anchor
        evidence = cost + offset @ prior @ offset + 2 * np.log(np.diag(factor[0])).sum()
        refined.append((evidence, transform @ x, transform[:_STATE], factor))

    evidence = np.array([result[0] for result in refined])
    weights = np.exp(-.5 * (evidence - evidence.min()))
    weights /= weights.sum()
    state = sum(weight * result[1][:_STATE] for weight, result in zip(weights, refined))
    posterior = np.zeros((_STATE, _STATE))
    for weight, (_, estimate, transform, factor) in zip(weights, refined):
        delta = estimate[:_STATE] - state
        conditional = transform @ cho_solve(factor, transform.T)
        posterior += weight * (conditional + np.outer(delta, delta))
    eta = _physical(state, data)
    return (*eta, np.r_[state, posterior[_TRIANGLE]])

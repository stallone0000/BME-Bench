"""Identify the calibration material and transfer its response to the production mesh."""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

import wall


LOW = np.array([140., 6., .8, 3., .025, .30, .0013])
HIGH = np.array([280., 22., 3., 7.5, .15, .52, .005])
SPAN = HIGH - LOW
LOADS = np.array([.8, 2., 4.7, 8.1, 12.5, 16.3, 19.6, 22.])


def material(x, mode):
    return np.r_[LOW + SPAN * x[:7], mode]


def readings(case, m, pressure):
    n = case['n']
    states = wall.sweep(case, m, pressure)
    a, b = states[:, n + 2:n + 4].T
    thickness = b - a
    return np.column_stack((np.log(a / case['a0']),
                            np.log(thickness / (case['b0'] - case['a0'])),
                            np.log(-2 * np.pi * states[:, n + 1]),
                            (states[:, n // 2] - .5 * (states[:, 0] + states[:, n])) / thickness,
                            states[:, n + 4]))


class Calibration:
    def __init__(self, case, mode):
        self.case = case
        self.mode = mode
        self.gauge = np.asarray(case['pressure'])
        self.p_std = case['p_std']
        self.sigma = np.asarray(case['sigma'])
        self.data = np.asarray(case['readings'], dtype=float) / self.sigma
        self.j = np.arange(len(self.gauge))
        self.t = self.j / 7 - 1
        self.centered_square = (self.j - 7.) ** 2

    def predict(self, x, pressure, jacobian, clock=None):
        if clock is None:
            clock = self.t
        order = np.argsort(pressure, kind='stable')
        inverse = np.argsort(order)

        def evaluate(params, p):
            return readings(self.case, material(params, self.mode), p[order])[inverse] / self.sigma

        base = evaluate(x, pressure)
        base[:, :2] += (.012 * x[7] + .010 * x[8] * clock)[:, None] / self.sigma[:2]
        if not jacobian:
            return base

        shape = base.shape
        sensitivity = np.zeros((*shape, 9))
        drift_free = base.copy()
        drift_free[:, :2] -= (.012 * x[7] + .010 * x[8] * clock)[:, None] / self.sigma[:2]
        step = 2e-5
        for k in range(7):
            shift = step if x[k] + step <= 1. else -step
            shifted = x.copy()
            shifted[k] += shift
            sensitivity[:, :, k] = (evaluate(shifted, pressure) - drift_free) / shift
        sensitivity[:, :2, 7] = .012 / self.sigma[:2]
        sensitivity[:, :2, 8] = (.010 * clock)[:, None] / self.sigma[:2]
        slope = (evaluate(x, pressure + step) - drift_free) / step
        return base, sensitivity, slope

    def initial(self, start=None, rows=None):
        """Fit with free gauge corrections to locate registration disturbances."""
        count = self.j.size
        visible = np.isfinite(self.data)
        if rows is not None:
            visible &= rows[:, None]
        if start is None:
            start = np.r_[np.full(7, .5), 0., 0., np.zeros(count)]
        lo = np.r_[np.zeros(7), -1., -1., np.full(count, -2.8)]
        hi = np.r_[np.ones(9), np.full(count, 2.8)]

        def residual(x):
            pred = self.predict(x, self.gauge + self.p_std * x[9:], False)
            return np.r_[(pred - self.data)[visible], x[9:]]

        def jac(x):
            _, dp, slope = self.predict(x, self.gauge + self.p_std * x[9:], True)
            dp_load = slope[:, :, None] * (self.p_std * np.eye(count))[:, None, :]
            return np.vstack((np.concatenate((dp, dp_load), axis=2)[visible],
                              np.column_stack((np.zeros((count, 9)), np.eye(count)))))

        return least_squares(residual, start, jac=jac, bounds=(lo, hi), loss='soft_l1',
                             f_scale=1.6, x_scale='jac', max_nfev=45, ftol=1e-7).x

    def clock_seeds(self, x, rows, limit):
        """Profile the clock frequency and curvature by linear least squares."""
        visible = np.isfinite(self.data) & rows[:, None]
        base, jac, slope = self.predict(x, self.gauge, True)
        target = (self.data - base)[visible]
        design = jac[visible]
        orthogonal, _ = np.linalg.qr(design, mode='reduced')
        target = target - orthogonal @ (orthogonal.T @ target)
        # The common gauge waveform shifts all five predictions according to
        # their load derivatives. The other five waveforms act on one channel.
        channel = np.zeros((*base.shape, 6))
        channel[:, :, :5] = np.eye(5)
        channel[:, :, 5] = -self.p_std * slope
        channel = channel[visible]
        indices = np.broadcast_to(self.j[:, None], base.shape)[visible]
        frequencies = np.linspace(2 * np.pi / 11, 2 * np.pi / 5, 41)
        curvatures = np.linspace(-.025, .025, 21)
        freq, curv = (v.ravel() for v in np.meshgrid(frequencies, curvatures))
        angle = freq[:, None] * indices + curv[:, None] * (indices - 7.) ** 2
        models = np.concatenate((np.sin(angle)[:, :, None] * channel,
                                 np.cos(angle)[:, :, None] * channel), axis=2)
        models -= orthogonal @ (orthogonal.T @ models)
        # A small ridge prevents spurious large waveforms in nearly singular
        # clock fits, especially when several contiguous frames are missing.
        transposed = models.transpose(0, 2, 1)
        gram = transposed @ models + .025 * np.eye(12)
        rhs = transposed @ target
        coeff = np.linalg.solve(gram, rhs[..., None])[..., 0]
        amplitudes = np.hypot(coeff[:, :6], coeff[:, 6:])
        score = np.sum((models @ coeff[..., None] - target[None, :, None]) ** 2, axis=(1, 2))
        score += np.sum((amplitudes - 1.415) ** 2, axis=1)
        seeds = []
        for index in np.argsort(score):
            w, b = freq[index], curv[index]
            if any(abs(w - a[9]) < .045 and abs(b - a[10]) < .005 for a in seeds):
                continue
            phase = np.arctan2(coeff[index, 6:], coeff[index, :6])
            seeds.append(np.r_[x[:9], w, b, 1.415, phase])
            if len(seeds) == limit:
                break
        return seeds

    def coherent(self, start, rows, max_steps=70, whiten=False):
        data = self.data[rows]
        visible = np.isfinite(data)
        j = self.j[rows]
        curvature = self.centered_square[rows]
        gauge = self.gauge[rows]
        clock = self.t[rows]
        lo = np.r_[np.zeros(7), -1., -1., 2 * np.pi / 11, -.025, 1.38, np.full(6, -np.inf)]
        hi = np.r_[np.ones(9), 2 * np.pi / 5, .025, 1.45, np.full(6, np.inf)]

        def wave(x):
            # Reflecting the arbitrary phases and curvature represents a
            # negative clock direction with a positive central frequency.
            angle = x[9] * j[:, None] + x[10] * curvature[:, None] + x[12:]
            return x[11] * np.sin(angle), angle

        if whiten:
            # Gauge jitter adds one shared pressure-dependent component to
            # the independent jitter of the observed channels in each frame.
            signal, _ = wave(start)
            _, _, slope = self.predict(start, gauge - self.p_std * signal[:, 5], True, clock)
            v = self.p_std * np.where(visible, slope, 0.)
            factor = np.sqrt(1. + np.sum(v ** 2, axis=1))
            weight = 1. / (factor * (factor + 1))

            def transform(values):
                shape = values.shape
                matrix = np.where(visible[..., None], values.reshape(*visible.shape, -1), 0.)
                projection = np.sum(v[..., None] * matrix, axis=1)
                matrix -= v[..., None] * (weight[:, None] * projection)[:, None, :]
                return matrix.reshape(shape)[visible]
        else:
            def transform(values):
                return values[visible]

        def residual(x):
            signal, _ = wave(x)
            pred = self.predict(x, gauge - self.p_std * signal[:, 5], False, clock)
            return transform(pred + signal[:, :5] - data)

        def jac(x):
            signal, angle = wave(x)
            _, dp, slope = self.predict(x, gauge - self.p_std * signal[:, 5], True, clock)
            cosine = x[11] * np.cos(angle)
            phase = -self.p_std * slope * cosine[:, 5, None]
            combined = cosine[:, :5] + phase
            amplitude = np.sin(angle[:, :5]) - self.p_std * slope * np.sin(angle[:, 5, None])
            phase_channels = cosine[:, :5, None] * np.eye(5)
            frequency = combined * j[:, None]
            drift = combined * curvature[:, None]
            return transform(np.concatenate((dp, frequency[..., None], drift[..., None],
                                             amplitude[..., None], phase_channels, phase[..., None]),
                                            axis=2))

        return least_squares(residual, start, jac=jac, bounds=(lo, hi), x_scale='jac',
                             max_nfev=max_steps, ftol=1e-10, xtol=1e-11, gtol=1e-9)


def registration_candidates(calibration, x):
    """Rank alternate four-frame masks using a local material fit."""
    base, sensitivity, slope = calibration.predict(x, calibration.gauge, True)
    observed = np.isfinite(calibration.data)
    data = np.where(observed, calibration.data - base, 0.)
    slope = calibration.p_std * np.where(observed, slope, 0.)
    sensitivity = np.where(observed[..., None], sensitivity, 0.)

    # Marginalize a unit-scale gauge error before comparing masks. Only the
    # retained frames contribute to each approximate material fit.
    precision = np.eye(5) - (slope[:, :, None] * slope[:, None, :]
                             / (1. + np.sum(slope ** 2, axis=1))[:, None, None])
    transposed = sensitivity.transpose(0, 2, 1) @ precision
    gram = transposed @ sensitivity
    rhs = (transposed @ data[..., None])[..., 0]
    missing = np.array(list(combinations(calibration.j, 4)))
    masks = np.ones((len(missing), calibration.j.size), dtype=bool)
    masks[np.arange(len(masks))[:, None], missing] = False
    normal = masks.astype(float) @ gram.reshape(15, -1)
    correction = np.linalg.solve(normal.reshape(-1, 9, 9) + .04 * np.eye(9),
                                 (masks @ rhs)[..., None])[..., 0]
    residual = data[None, ...] - np.einsum('jck,mk->mjc', sensitivity, correction)
    cost = np.einsum('mj,mjc,jcd,mjd->m', masks, residual, precision, residual,
                     optimize=True)
    # A plausible rejected frame has a large disturbance in every available
    # measurement channel. Permit either common sign and account for
    # the full allowed gauge shift and measurement interference.
    excess = 2.1 + 1.45 * np.abs(slope)
    bad = ~masks[:, :, None] & observed
    positive = np.maximum(10. - excess - residual, 0.) + np.maximum(residual - 19. - excess, 0.)
    negative = np.maximum(10. - excess + residual, 0.) + np.maximum(-residual - 19. - excess, 0.)
    cost += .5 * np.minimum(np.sum(bad * positive ** 2, axis=1),
                             np.sum(bad * negative ** 2, axis=1)).sum(axis=1)
    return masks[np.argsort(cost)]


def estimate(case):
    candidates = []
    for mode in (0, 1):
        calibration = Calibration(case, mode)
        x = calibration.initial()
        pred = calibration.predict(x, calibration.gauge + calibration.p_std * x[9:], False)
        errors = np.sqrt(np.nanmean((pred - calibration.data) ** 2, axis=1))
        rows = np.ones(errors.size, dtype=bool)
        rows[np.argsort(errors)[-4:]] = False
        candidates.append((np.sum(np.sort(errors)[:-4] ** 2), calibration, x, rows))

    best = None

    def try_masks(calibration, x, masks, seed_count, max_steps):
        nonlocal best
        for rows in masks:
            clean = calibration.initial(x, rows)
            for seed in calibration.clock_seeds(clean, rows, seed_count):
                result = calibration.coherent(seed, rows, max_steps=max_steps)
                error = np.linalg.norm(result.fun)
                if best is None or error < best[0]:
                    best = error, result.x, calibration.mode
                if error < .005:
                    refined = calibration.coherent(result.x, rows, max_steps=20, whiten=True)
                    return refined.x[:7], calibration.mode
        return None

    candidates.sort(key=lambda entry: entry[0])
    ranked = []
    for _, calibration, x, rows in candidates:
        found = try_masks(calibration, x, [rows], 2, 40)
        if found is not None:
            return found
        masks = registration_candidates(calibration, x)
        alternate = [mask for mask in masks[:16] if not np.array_equal(mask, rows)]
        found = try_masks(calibration, x, alternate[:2], 2, 40)
        if found is not None:
            return found
        ranked.append(alternate)

    for first, last in ((2, 6), (6, 16)):
        for (_, calibration, x, _), masks in zip(candidates, ranked):
            found = try_masks(calibration, x, masks[first:last], 2, 40)
            if found is not None:
                return found
    for (_, calibration, x, rows), masks in zip(candidates, ranked):
        found = try_masks(calibration, x, [rows, *masks[:2]], 8, 65)
        if found is not None:
            return found
    return best[1][:7], best[2]


def fields(case, m):
    """Evaluate validation entries at the quadrature points used by the kernels."""
    n = case['n']
    states = wall.sweep(case, m, LOADS)
    a, b = states[:, n + 2:n + 4].T
    h = ((b - a) / n)[:, None, None]
    q = states[:, n + 1]
    u = states[:, :n + 1]
    f = (1 + np.array([-1., 1.]) / np.sqrt(3)) / 2
    depth = (np.arange(n)[:, None] + f) / n
    radius = a[:, None, None] + n * h * depth
    du = np.diff(u, axis=1)[..., None]
    u_gp = u[:, :-1, None] + du * f
    inverse_radial = 1 - du / h
    inverse_hoop = 1 - u_gp / radius
    phi = 1 - (1 - m[5]) * inverse_radial * inverse_hoop
    k = (.001 * m[6] * ((1 - m[5]) / (1 - phi)) ** 2 * (phi / m[5]) ** 3)
    drop = -q[:, None] * np.mean(1 / (k * radius), axis=-1) * h[..., 0]
    pressure = np.cumsum(drop[:, ::-1], axis=1)[:, -2::-1]

    hoop_nodes = 1 + m[4] * (np.arange(n + 1) / n - .5)

    def cached_profile(nodes):
        gp = nodes[:-1, None] + np.diff(nodes)[:, None] * f
        return gp[:, :1] + np.diff(gp, axis=1) * f

    lambda_r = 1 / inverse_radial
    if m[7] == 1:
        lambda_r = lambda_r * cached_profile(1 / hoop_nodes)
    lambda_theta = cached_profile(hoop_nodes) / inverse_hoop
    volume = lambda_r * lambda_theta
    reduced_z = volume ** (-1 / 3)
    squares = np.stack(((lambda_r * reduced_z) ** 2, (lambda_theta * reduced_z) ** 2,
                        reduced_z ** 2), axis=-1)
    strain = .5 * (squares - 1)
    fung = np.array([[.0089, .0193, .0295], [.0193, .9925, .0749], [.0295, .0749, .4180]])
    gradient = strain @ fung
    energy = np.sum(strain * gradient, axis=-1)
    stress = gradient * squares
    iso = (m[0] * np.exp(energy) / volume)[..., None] * (stress - stress.mean(axis=-1, keepdims=True))
    delta = volume - 1
    expansion = np.maximum(delta, 0.) + 1e-12
    vol = m[1] * np.where(delta > 0, (m[2] * m[3] * expansion ** (m[3] - 1) + delta)
                         * np.exp(m[2] * expansion ** m[3] + .5 * delta ** 2),
                         .5 * (volume - 1 / volume))
    geometry = np.stack((b - a, b + a, (b - a) * (b + a)), axis=1)
    return (geometry[2:] / geometry[1], q, phi, pressure, iso[..., 0] + vol, iso[..., 1] + vol)


def validation_entries(case, m, coarse_n):
    geometry, flux, phi, pressure, radial, hoop = fields(case, m)
    stride = case['n'] // coarse_n

    def cell_average(field):
        return field.reshape(len(LOADS), coarse_n, 2 * stride).mean(axis=-1).ravel()

    return (geometry.ravel(), flux, cell_average(phi), pressure[:, stride - 1::stride].ravel(),
            cell_average(radial), cell_average(hoop))


MEAN_LIMIT = np.array([.450, .389, .392, 1.01, 1.26, 1.23])
INDIVIDUAL_LIMIT = np.array([.627, .592, .598, 1.24, 1.28, 1.51])


def transfer(case, x, mode):
    n = case['n']
    fine = dict(case, n=2 * n)
    target = validation_entries(fine, material(x, mode), n)
    relative = [target[0], target[1], 1., 1., 1., 1.]
    coarse = validation_entries(case, material(x, mode), n)
    denominators = [scale * max(np.mean(np.abs((v - t) / scale)), 1e-12)
                    for v, t, scale in zip(coarse, target, relative)]
    lengths = [len(v) for v in target]
    total = sum(lengths)

    def errors(params):
        response = validation_entries(case, material(params, mode), n)
        return np.concatenate([(v - t) / scale for v, t, scale in zip(response, target, denominators)])

    # Minimize the largest axis score relative to its mean ceiling. Auxiliary
    # variables represent entrywise absolute errors for the linearized response.
    summarize = np.zeros((6, total))
    end = 0
    for axis, length in enumerate(lengths):
        summarize[axis, end:end + length] = 1. / length
        end += length
    summarize = csr_matrix(summarize)
    identity = eye(total, format='csr')
    zero_column = csr_matrix((total, 1))
    zero_material = csr_matrix((6, 7))
    objective = np.r_[np.zeros(total + 7), 1.]
    params = x.copy()
    base = errors(params)

    def merit(residual):
        scores = summarize @ np.abs(residual)
        violation = max(0., np.max(scores / INDIVIDUAL_LIMIT) - 1.)
        return violation, np.max(scores / MEAN_LIMIT)

    best_params = params
    best_merit = merit(base)
    for _ in range(3):
        step = 1e-5
        directions = np.where(params + step <= 1., step, -step)
        gradient = np.column_stack([(errors(params + shift) - base) / delta
                                     for shift, delta in zip(np.diag(directions), directions)])
        bounds = [(-value / step, (1 - value) / step) for value in params]
        bounds += [(0, None)] * (total + 1)
        jac = csr_matrix(gradient * step)
        linear = vstack((hstack((jac, -identity, zero_column)),
                         hstack((-jac, -identity, zero_column)),
                         hstack((zero_material, summarize, csr_matrix(-MEAN_LIMIT[:, None]))),
                         hstack((zero_material, summarize, csr_matrix((6, 1))))), format='csr')
        rhs = np.r_[-base, base, np.zeros(6), INDIVIDUAL_LIMIT - .005]
        result = linprog(objective, A_ub=linear, b_ub=rhs, bounds=bounds, method='highs')
        if not result.success:
            # Retain a direction when the individual constraints are infeasible.
            relaxed = vstack((linear[:2 * total],
                              hstack((zero_material, summarize, csr_matrix(-INDIVIDUAL_LIMIT[:, None])))),
                             format='csr')
            result = linprog(objective, A_ub=relaxed, b_ub=rhs[:-6],
                             bounds=bounds, method='highs')
        if not result.success:
            break
        update = step * result.x[:7]
        params = np.clip(params + update, 0., 1.)
        base = errors(params)
        current_merit = merit(base)
        if current_merit < best_merit:
            best_params, best_merit = params, current_merit
        if np.max(np.abs(update)) < 1e-7:
            break
    return material(best_params, mode)


def identify(case):
    if len(case['pressure']) == 2:
        return material(np.full(7, .5), 0)
    x, mode = estimate(case)
    return transfer(case, x, mode)

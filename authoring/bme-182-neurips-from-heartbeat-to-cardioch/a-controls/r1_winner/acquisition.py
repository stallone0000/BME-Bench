"""Estimate lead-local timing and gain from a single gated voltage window."""
import numpy as np

# Calibrated electrode polarities, in acquisition channel order.
_POLARITY = np.array([1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1])

_TIME = np.arange(600)
_QTIME = (_TIME + 300) % 600 - 300
_H = 2 * _TIME / 599 - 1
_BASE = np.stack([np.ones(600), _H, np.cos(np.pi * _H), np.sin(np.pi * _H)], -1)
_BASE_PREC = 1 / np.array([.13, .07, .055, .055])**2
_P_WAVE = .11 * np.exp(-.5 * ((_TIME - 512) / 12)**2)


def _template(t, wave):
    if wave == 0:
        terms = ((1., 0., 4.6), (-.23, -10., 3.2), (-.36, 12., 4.7))
    else:
        terms = ((.31, 0., 21.), (.055, -24., 14.))
    value = np.zeros_like(t, dtype=float)
    derivative = np.zeros_like(t, dtype=float)
    for height, center, width in terms:
        gaussian = height * np.exp(-.5 * ((t - center) / width)**2)
        value += gaussian
        derivative += gaussian * (t - center) / width**2
    return value, derivative


def _bursts(residual, valid, sigma, ar):
    # Search contiguous intervals on the acquisition clock. A shorter window
    # locates the burst and the longer windows recover its boundaries.
    variance = .40**2 * (1 + ar**2)
    ratio = 1 + variance / np.maximum(sigma**2, 1e-12)
    evidence = .5 * (np.minimum(residual**2, 1600.) * (1 - 1 / ratio) - np.log(ratio))
    evidence = np.where(valid, evidence, 0.)
    cumulative = np.pad(np.cumsum(np.concatenate([evidence, evidence[:, :40]], axis=1), axis=1),
                        ((0, 0), (1, 0)))
    scores = np.stack([cumulative[:, k:k + 600] - cumulative[:, :600]
                       for k in range(14, 40, 2)], axis=1)
    best = scores.reshape(len(residual), -1).argmax(axis=1)
    hit = scores.reshape(len(residual), -1)[np.arange(len(residual)), best] > 14.
    start = best % 600
    width = 14 + 2 * (best // 600)
    return hit[:, None] & (((_TIME - start[:, None] + 1) % 600) <= width[:, None] + 1)


def _qrs_ambiguity(param, wy, wb, whiten, previous, rho, valid, burst, scale, twave):
    # A gap may leave only one lobe of the QRS visible. Check distant timing
    # alternatives before treating the curvature of a single fit as evidence.
    qrs = np.abs(_QTIME) < 42
    rows = np.flatnonzero(np.any((~valid | burst) & qrs, axis=-1) & valid.any(axis=-1))
    if not len(rows):
        return rows, np.empty(0)
    grid = np.arange(-64., 65., 1.)
    template, _ = _template(_QTIME[None, :] - grid[:, None], 0)
    samples = np.flatnonzero(np.abs(_QTIME) < 105)
    alternate = np.empty(len(rows))
    for start in range(0, len(rows), 24):
        chunk = rows[start:start + 24]
        select = np.ix_(chunk, samples)
        local = wy[select] - (wb[select] @ param[chunk, 4:, None])[..., 0] - twave[select]
        mask = valid[select] & ~burst[select]
        dictionary = template.T[samples] - rho[select][..., None] * template.T[previous[select]]
        dictionary *= (whiten[select] * mask * scale[chunk])[..., None]
        numerator = (local[:, None, :] @ dictionary)[:, 0]
        denom = np.sum(dictionary**2, axis=1)
        amplitude = np.clip(numerator / np.maximum(denom, 1e-9), .08, 5.)
        logp = amplitude * numerator - .5 * amplitude**2 * denom
        logp -= .5 * (np.log(amplitude) / 1.35)**2 + .5 * (grid / 20.)**2
        logp -= logp.max(axis=-1, keepdims=True)
        probabilities = np.exp(logp)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        distance = np.abs(grid - param[chunk, :1])
        alternate[start:start + len(chunk)] = np.sum(probabilities * (distance > 4.), axis=-1)
    return rows, alternate


def measure(trace, calibration):
    """Return contact timings, log gains, and their local standard errors."""
    batch = len(trace)
    tp, sigma, ar = (float(calibration[k]) for k in ('tp', 'sigma', 'ar'))
    sigma = max(sigma, 1e-6)
    scale = np.tile(_POLARITY * calibration['mv'], batch)[:, None]
    y = trace.reshape(-1, 600) - scale * _P_WAVE
    valid = np.isfinite(y)
    y = np.where(valid, y, 0.)
    rows = len(y)
    times = (_QTIME, _TIME - tp)

    # Use quiet samples to initialize the baseline and use matched filters for
    # timing initialization even when the nominal centers are missing.
    quiet = valid & (np.abs(_QTIME) > 68) & (np.abs(_TIME - tp) > 103)
    base = np.zeros((rows, 4))
    diag_base = np.diag(_BASE_PREC) * sigma**2
    weight = quiet.astype(float)
    for _ in range(3):
        base = np.linalg.solve(_BASE.T @ (weight[..., None] * _BASE) + diag_base,
                               (_BASE.T @ (weight * y)[..., None]))[..., 0]
        res = y - base @ _BASE.T
        weight = quiet / np.maximum(1., np.abs(res) / max(2.8 * sigma, .025))
    contact = np.zeros((rows, 4))
    normalized = res / scale
    for wave, grid in enumerate((np.arange(-44, 45, 2), np.arange(-76, 77, 4))):
        templates, _ = _template(times[wave][None] - grid[:, None], wave)
        dictionary = templates.T
        cap = 2.4 if wave == 0 else .9
        numerator = (valid * np.clip(normalized, -.65 * cap, cap)) @ dictionary
        denominator = valid @ dictionary**2
        nominal = np.sum(dictionary**2, axis=0).mean()
        merit = numerator / np.sqrt(np.maximum(.15 * nominal, denominator))
        merit -= (.025 if wave == 0 else .014) * (grid / (16 if wave == 0 else 30))**2
        best = merit.argmax(axis=1)
        index = np.arange(rows)
        contact[:, wave] = grid[best]
        amplitude = numerator[index, best] / np.maximum(denominator[index, best], .15 * nominal)
        contact[:, wave + 2] = np.log(np.clip(amplitude, .22, 3.5))

    previous = np.maximum.accumulate(np.where(valid, _TIME, -1), axis=1)
    previous = np.pad(previous[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    rho = np.where(previous >= 0, ar**(_TIME - previous), 0.)
    previous = np.maximum(previous, 0)
    whiten = valid / (sigma * np.sqrt(np.maximum(1 - rho**2, 1e-8)))
    ri = np.arange(rows)[:, None]
    wy = whiten * (y - rho * y[ri, previous])
    wb = whiten[..., None] * (_BASE - rho[..., None] * _BASE[previous])

    prior = np.diag(np.r_[1 / np.array([28., 55., 2.2, 2.2])**2, _BASE_PREC])
    param = np.concatenate([contact, base], axis=1)
    burst = np.zeros_like(valid)
    for iteration in range(16):
        t0, t1, g0, g1 = param[:, :4].T
        q, dq = _template(times[0] - t0[:, None], 0)
        t, dt = _template(times[1] - t1[:, None], 1)
        a0, a1 = scale * np.exp(g0[:, None]), scale * np.exp(g1[:, None])
        jac = np.stack([a0 * dq, a1 * dt, a0 * q, a1 * t], axis=-1)
        jac = whiten[..., None] * (jac - rho[..., None] * jac[ri, previous])
        prediction = jac[..., 2] + jac[..., 3] + (wb @ param[:, 4:, None])[..., 0]
        residual = wy - prediction
        if iteration in (5, 10):
            typical = sigma * np.sqrt(np.maximum(1 - rho**2, 1e-8))
            burst = _bursts(residual, valid, typical, ar)
        # Downweight impulsive observations and discard detected burst windows.
        clip = 2.8 if iteration < 5 else 4.2
        weight = (valid & ~burst) / np.maximum(1., np.abs(residual) / clip)**2
        jac = np.concatenate([jac, wb], axis=-1)
        jt = (weight[..., None] * jac).swapaxes(1, 2)
        info = jt @ jac + prior
        rhs = jt @ residual[..., None] - prior @ param[..., None]
        if iteration == 15:
            break
        step = np.linalg.solve(info, rhs)[..., 0]
        limiter = np.maximum(1., np.max(np.abs(step[:, :4]) / [4., 8., .45, .45], axis=1))
        param += step / limiter[:, None]
        param[:, :4] = np.clip(param[:, :4], [-65., -105., -2.3, -2.3],
                              [65., 105., 1.65, 1.65])

    cov = np.linalg.inv(info)
    error = np.sqrt(np.diagonal(cov, axis1=1, axis2=2)[:, :4]).copy()
    questionable, alternative = _qrs_ambiguity(
        param, wy, wb, whiten, previous, rho, valid, burst, scale,
        whiten * (a1 * t - rho * (a1 * t)[ri, previous]))
    error[questionable, 0] = np.hypot(error[questionable, 0], 8. * alternative)
    error[questionable, 2] = np.hypot(error[questionable, 2], .38 * alternative)
    # A missing wave carries no useful timing or amplitude information.
    weak = (error > [11., 22., .75, .75]) | (valid.sum(axis=1)[:, None] < 12)
    error = np.where(weak, 1e4, error * [1.035, 1.045, 1.035, 1.045])
    result = np.where(weak, 0., param[:, :4])
    return result.reshape(batch, 12, 4), error.reshape(batch, 12, 4)

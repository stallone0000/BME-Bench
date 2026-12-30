"""Fit the calibrated voltage templates at each beat and contact."""

import numpy as np
from threadpoolctl import threadpool_limits

from phantom import SIGN, pulse


_TIME = np.arange(600.)
_QTIME = (_TIME + 300.) % 600. - 300.
_U = _TIME / 299.5 - 1
_BASELINE = np.stack((np.ones(600), _U, np.cos(np.pi * _U), np.sin(np.pi * _U)), axis=-1)
_BASE_PRECISION = np.array([.13, .07, .055, .055]) ** -2


def _template(time, wave):
    if wave == 0:
        offsets, widths, heights = (0, -10, 12), (4.6, 3.2, 4.7), (1, -.23, -.36)
    else:
        offsets, widths, heights = (0, -24), (21, 14), (.31, .055)
    value = 0.
    slope = 0.
    for offset, width, height in zip(offsets, widths, heights):
        d = (time - offset) / width
        component = height * np.exp(-.5 * d * d)
        value = value + component
        slope = slope + component * d / width
    return value, slope


def _inlier_precision(residual, present):
    """Posterior sample precision for quiet and broadband intervals."""
    squared = residual**2
    quiet = -.5 * squared
    moderate = np.log(.30 / 3.) - squared / 18.
    broad = np.log(.60 / 10.) - squared / 200.
    wide = np.log(.10 / 25.) - squared / 1250.
    noisy = np.logaddexp(np.logaddexp(moderate, broad), wide)
    noisy_precision = (np.exp(moderate - noisy) / 9. + np.exp(broad - noisy) / 100.
                       + np.exp(wide - noisy) / 625.)
    evidence = np.where(present, noisy - quiet, 0.).clip(-50., 50.)
    ratio = np.exp(np.concatenate((evidence[:, -16:], evidence, evidence[:, :16]), axis=1)).T
    enter, leave = .0018, .054
    prior = enter / (enter + leave)

    def predict(sequence):
        predictions = np.empty_like(sequence)
        probability = np.full(sequence.shape[1], prior)
        for i, likelihood in enumerate(sequence):
            predictions[i] = probability / (1 - probability)
            evidence_odds = predictions[i] * likelihood
            probability = enter + (1 - enter - leave) * evidence_odds / (1 + evidence_odds)
        return predictions

    odds = predict(ratio) * predict(ratio[::-1])[::-1] * ratio
    odds *= (1 - prior) / prior
    odds = odds[16:-16].T
    return present * (1 + odds * noisy_precision) / (1 + odds)


def _fit_contacts(trace, calibration):
    samples = trace.reshape(-1, 600)
    present = np.isfinite(samples)
    n = np.arange(600)
    last = np.maximum.accumulate(np.where(present, n, -1), axis=-1)
    previous = np.concatenate((np.full_like(last[:, :1], -1), last[:, :-1]), axis=1)
    ar = float(calibration['ar'])
    correlation = np.where(previous >= 0, ar ** (n - previous), 0.)
    previous = previous.clip(0)
    precision = 1 / (max(float(calibration['sigma']), 1e-6) *
                     np.sqrt(np.maximum(1 - correlation**2, 1e-8)))
    rows = np.arange(len(samples))[:, None]
    channel = np.tile(SIGN * calibration['mv'], len(trace))

    def whiten(a):
        if a.ndim == 2:
            return (a - correlation * a[rows, previous]) * precision
        return (a - correlation[..., None] * a[rows, previous]) * precision[..., None]

    atrial = .11 * np.exp(-.5 * ((_TIME - 512) / 12.)**2)
    data = whiten(np.where(present, samples, 0) - channel[:, None] * atrial)
    base = whiten(np.broadcast_to(_BASELINE, (len(samples), 600, 4)))
    ttime = _TIME - calibration['tp']
    quiet = present & (abs(_QTIME) > 37) & (abs(ttime) > 88)
    quiet &= quiet[rows, previous] | (correlation == 0)
    weights = quiet.astype(float)
    for _ in range(4):
        jt = (base * weights[..., None]).transpose(0, 2, 1)
        normal = jt @ base + np.diag(_BASE_PRECISION)
        baseline = np.linalg.solve(normal, jt @ data[..., None])[..., 0]
        residual = data - (base @ baseline[..., None])[..., 0]
        weights = quiet * np.minimum(1., 2.3 / np.maximum(abs(residual), 1e-8))

    for wave, time, shifts, region in (
        (0, _QTIME, np.arange(-24., 25., 2.), abs(_QTIME) < 54),
        (1, ttime, np.arange(-54., 55., 3.), abs(ttime) < 116),
    ):
        # Restrict the grid search to samples that carry this template.
        cols = np.flatnonzero(region)
        loc, gain = _initial_shift_region(
            time, shifts, wave, cols, residual, present, channel, previous, correlation, precision,
        )
        if wave == 0:
            q, gq = loc, gain
        else:
            t, gt = loc, gain

    params = np.column_stack((q, t, gq, gt, baseline))
    prior = np.r_[np.array([30., 75., 2., 2.]) ** -2, _BASE_PRECISION]
    limits = np.array([32., 70., 1.8, 1.8])
    jumps = np.array([3.5, 8., .36, .36, .12, .12, .12, .12])
    for iteration in range(13):
        q, t, gq, gt = params[:, :4].T[..., None]
        vq, dq = _template(_QTIME - q, 0)
        vt, dt = _template(ttime - t, 1)
        aq = channel[:, None] * np.exp(gq)
        at = channel[:, None] * np.exp(gt)
        signals = whiten(np.stack((aq * dq, at * dt, aq * vq, at * vt), axis=-1))
        residual = data - signals[..., 2] - signals[..., 3] - (base @ params[:, 4:, None])[..., 0]
        if iteration < 2:
            weights = present * np.minimum(1., 3.5 / np.maximum(abs(residual), 1e-8))
        else:
            weights = _inlier_precision(residual, present)
        jac = np.concatenate((signals, base), axis=-1)
        jt = (jac * weights[..., None]).transpose(0, 2, 1)
        normal = jt @ jac + np.diag(prior)
        gradient = (jt @ residual[..., None])[..., 0] - prior * params
        if iteration == 12:
            break
        step = np.linalg.solve(normal, gradient[..., None])[..., 0]
        params += step / np.maximum(1., np.max(abs(step) / jumps, axis=-1, keepdims=True))
        params[:, :4] = params[:, :4].clip(-limits, limits)

    covariance = np.linalg.inv(normal)
    uncertainty = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1)[:, :4]).copy()
    # Very little local template information can leave the nonlinear fit
    # center dependent on its weak regularization.
    uncertainty = np.hypot(uncertainty, .20 * uncertainty**2 / np.array([1., 3., .1, .14]))
    return params[:, :4].reshape(*trace.shape[:2], 4), uncertainty.reshape(*trace.shape[:2], 4)


def _initial_shift_region(time, shifts, wave, cols, residual, present, channel,
                          previous, correlation, precision):
    grid = pulse(time[None, :] - shifts[:, None], wave).T
    grid = grid[cols] - correlation[:, cols, None] * grid[previous[:, cols]]
    grid *= (channel[:, None] * precision[:, cols])[..., None]
    residual = residual[:, cols]
    present = present[:, cols]
    weights = (present * np.minimum(1., 10. / np.maximum(abs(residual), 1e-8)))[..., None]
    threshold = 5.0
    for _ in range(2):
        response = (grid * weights * residual[..., None]).sum(axis=1)
        energy = (grid**2 * weights).sum(axis=1)
        gain = np.clip((response + 2.) / (energy + 2.), .17, 4.5)
        error = abs(residual[..., None] - grid * gain[:, None])
        weights = present[..., None] * np.minimum(1., threshold / np.maximum(error, 1e-8))
    loss = np.where(error < threshold, error**2, threshold * (2 * error - threshold))
    score = -(loss * present[..., None]).sum(axis=1) - 2 * (gain - 1)**2
    score -= (shifts / (11. if wave == 0 else 25.))**2
    best = score.argmax(axis=1)
    return shifts[best], np.log(gain[np.arange(len(best)), best])


def measure(trace, calibration):
    """Return location and positive uncertainty, each (beats,12,4)."""
    with threadpool_limits(limits=1, user_api='blas'):
        return _fit_contacts(trace, calibration)

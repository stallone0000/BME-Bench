"""Recover cortical band amplitudes and their uncertainty from the sensor fields."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, ndtr, softmax
from threadpoolctl import threadpool_limits


REFERENCE = np.repeat([8., 5.], 3)
ACTIVE = np.arange(3, 14)
BINS = np.r_[8:13, 18:23]
OFF_BAND = np.setdiff1d(np.arange(1, 100), BINS)
WINDOWS = 16
ELECTRODES = 16
SIZE = WINDOWS * ELECTRODES
REFERENCE_POWER = np.tile(REFERENCE**2, WINDOWS)
ACTIVE_INDEX = (ACTIVE[:, None] * 6 + np.arange(6)).ravel()
WINDOW_INDEX = np.arange(WINDOWS)[:, None, None]
ELECTRODE_INDEX = np.arange(ELECTRODES)
BLOCK_ROW = WINDOW_INDEX * ELECTRODES + ELECTRODE_INDEX[None, :, None]
BLOCK_COL = WINDOW_INDEX * ELECTRODES + ELECTRODE_INDEX[None, None, :]


def _spectra(eeg):
    fft = np.fft.rfft(eeg, axis=-1)
    off_power = np.abs(fft[..., OFF_BAND]) ** 2
    floor = off_power.mean(axis=-1)
    typical = np.maximum(np.median(floor, axis=-1, keepdims=True), 1.e-10)
    ratio = floor / typical
    concentrated = off_power.max(axis=-1) > 17. * typical
    usable = (ratio > 0.25) & (ratio < 2.8) & ~concentrated
    variance = (typical / 200.**2) * np.maximum(1., ratio / 1.35)
    std = np.sqrt(np.maximum(variance, 1.e-12))
    weight = np.where(usable, 1. / std, 0.)
    spectrum = fft[..., BINS] * (np.sqrt(2.) / 200.)
    quadratures = np.stack((spectrum.real, spectrum.imag), axis=-1)
    return quadratures.reshape(*weight.shape, 20), weight


def _initial_gain_covariance():
    distance = np.abs(np.arange(WINDOWS)[:, None] - np.arange(WINDOWS))
    scaled = np.sqrt(5.) * distance / 4.3
    temporal = 0.28**2 + 0.14**2 * (1. + scaled + scaled**2 / 3.) * np.exp(-scaled)
    temporal += np.eye(WINDOWS) * 0.006**2
    return temporal


def _gain_precision(temporal):
    precision = np.kron(np.linalg.inv(temporal), np.eye(ELECTRODES))
    # The spatially uniform log gain is fixed by the geometric mean convention.
    precision[BLOCK_ROW, BLOCK_COL] += 1.e5 / ELECTRODES
    return precision


def _fit_fields(spectrum, weight, maps, precision, learn, screen=True):
    weighted_data = spectrum * weight[..., None]
    base = weight[..., None] * maps
    gain = np.zeros((WINDOWS, ELECTRODES))

    def evaluate(log_gain):
        fields = base * np.exp(log_gain[..., None])
        # SVD also handles windows with too few surviving electrodes.
        left, singular, right = np.linalg.svd(fields, full_matrices=False)
        inverse = singular / (singular**2 + 0.018**2)
        unmix = (right.swapaxes(-2, -1) * inverse[:, None, :]) @ left.swapaxes(-2, -1)
        coefficients = unmix @ weighted_data
        fitted = fields @ coefficients
        residual = weighted_data - fitted
        objective = (
            np.sum(residual**2) + 0.018**2 * np.sum(coefficients**2)
            + log_gain.ravel() @ precision @ log_gain.ravel()
        )
        return objective, fields, unmix, coefficients, fitted, residual

    def curvature(fields, unmix, fitted):
        residual_projector = np.eye(ELECTRODES) - fields @ unmix
        hessian = precision.copy()
        hessian[BLOCK_ROW, BLOCK_COL] += residual_projector * (fitted @ fitted.swapaxes(-2, -1))
        return cho_factor(hessian, lower=True, check_finite=False)

    state = evaluate(gain)
    for _ in range(12):
        _, fields, unmix, _, fitted, residual = state
        factor = curvature(fields, unmix, fitted)
        gradient = (fitted * residual).sum(-1).ravel() - precision @ gain.ravel()
        update = cho_solve(factor, gradient, check_finite=False).reshape(gain.shape)
        update -= update.mean(axis=-1, keepdims=True)
        largest = np.abs(update).max()
        if largest < 0.00045:
            break
        update *= min(1., 0.25 / largest)
        for scale in (1., 0.5, 0.25, 0.125):
            candidate = gain + scale * update
            trial = evaluate(candidate)
            if trial[0] < state[0]:
                gain, state = candidate, trial
                break
        else:
            break

    _, fields, unmix, coefficients, fitted, residual = state
    if screen:
        leverage = np.einsum('wes,wse->we', fields, unmix)
        score = (residual**2).sum(-1) / np.maximum(1. - leverage, 0.025)
        worst = score.argmax(axis=-1)
        time = np.arange(WINDOWS)
        suspect = (score[time, worst] > 70.) & ((weight > 0.).sum(axis=-1) >= 9)
        if suspect.any():
            revised_weights = weight.copy()
            revised_weights[time[suspect], worst[suspect]] = 0.
            return _fit_fields(spectrum, revised_weights, maps, precision, learn, screen=False)
    factor = curvature(fields, unmix, fitted)
    if learn:
        posterior = cho_solve(factor, np.eye(SIZE), check_finite=False)
        posterior = posterior.reshape(WINDOWS, ELECTRODES, WINDOWS, ELECTRODES)
        gain_second_moment = (gain @ gain.T + np.einsum('ieje->ij', posterior)) / (ELECTRODES - 1)
        return (gain_second_moment,)

    cortical = coefficients[:, :3].reshape(WINDOWS, 3, 2, 10).transpose(0, 2, 1, 3)
    cortical = cortical.reshape(WINDOWS, 6, 10)
    fitted = fitted.reshape(WINDOWS, ELECTRODES, 2, 10).transpose(0, 2, 1, 3)
    unmix = np.tile(unmix[:, :3], (1, 2, 1))
    coefficient_cov = unmix @ unmix.swapaxes(-1, -2)
    coefficient_var = np.diagonal(coefficient_cov, axis1=-2, axis2=-1)
    power = (cortical**2).sum(-1)
    # Stabilize the norm near the noise floor. The observation model below
    # applies the same transform to predicted signal and noise power.
    norm_power = np.maximum(power + 4. * coefficient_var, (0.025 * REFERENCE)**2)
    measured = 0.5 * np.log(norm_power / REFERENCE**2)
    cross_power = cortical @ cortical.swapaxes(-1, -2)
    cov = coefficient_cov * cross_power
    cov -= 5. * coefficient_cov**2
    diagonal = np.arange(6)
    cov[:, diagonal, diagonal] = np.maximum(
        cov[:, diagonal, diagonal], 5. * coefficient_var**2
    )
    cov[:, :3, 3:] = 0.
    cov[:, 3:, :3] = 0.
    # Removing the expected noise can produce an indefinite plug-in covariance
    # in very low SNR windows. Limit the correction to its positive spectrum.
    values, vectors = np.linalg.eigh(cov)
    cov = (vectors * np.maximum(values, 0.)[:, None, :]) @ vectors.swapaxes(-1, -2)
    cov /= norm_power[..., :, None] * norm_power[..., None, :]
    cov[:, diagonal, diagonal] += 0.004**2 + 3. * (power < 1.e-8)

    dot = np.einsum('wbck,wbek->wbce', cortical.reshape(WINDOWS, 2, 3, 10), fitted)
    jac = -unmix * dot.reshape(WINDOWS, 6, ELECTRODES) / norm_power[..., None]
    jac = np.clip(jac, -12., 12.)
    jac = (np.eye(WINDOWS)[:, None, :, None] * jac[:, :, None, :]).reshape(96, SIZE)
    gain_cov = cho_solve(factor, jac.T, check_finite=False)
    covariance = jac @ gain_cov
    indices = np.arange(96).reshape(WINDOWS, 6)
    covariance[indices[:, :, None], indices[:, None, :]] += cov
    return measured, covariance, coefficient_var


def _measure(spectra, weights, maps, temporal, learn=False):
    precision = _gain_precision(temporal)
    observations = [_fit_fields(x, w, m, precision, learn) for x, w, m in zip(spectra, weights, maps)]
    return tuple(np.stack(items) for items in zip(*observations))


def _calibrate_gains(spectra, weights, maps):
    initial = temporal = _initial_gain_covariance()
    if len(maps) >= 12:
        # Pool posterior second moments across calibration subjects to learn
        # the window-to-window structure of the gain drift.
        for _ in range(3):
            (moments,) = _measure(spectra, weights, maps, temporal, learn=True)
            temporal = 0.12 * initial + 0.88 * moments.mean(axis=0)
    return temporal


def _response_prior(response, resting):
    response = response[:, ACTIVE].reshape(len(response), -1).astype(np.float64)
    resting = resting.astype(np.float64)
    response_mean = response.mean(axis=0)
    rest_mean = resting.mean(axis=0)
    centered = response - response_mean
    denom = max(len(response) - 1, 1)
    empirical = centered.T @ centered / denom
    # Regularize the sample covariance with a time-stationary covariance
    # estimated by pooling windows and using the same six coordinates.
    trajectories = centered.reshape(len(response), len(ACTIVE), 6)
    spatial = np.einsum('bti,btj->ij', trajectories, trajectories) / (denom * len(ACTIVE))
    lags = np.abs(ACTIVE[:, None] - ACTIVE[None, :])
    smooth = np.kron(np.exp(-0.5 * (lags / 1.4)**2), spatial)
    prototype_scale = 0.68 if len(response) >= 12 else 0.
    response_cov = (0.72 - prototype_scale**2) * empirical + 0.28 * smooth
    response_cov += np.eye(len(response_mean)) * 0.03**2
    prototypes = prototype_scale * centered.T
    rest_cov = np.atleast_2d((resting - rest_mean).T @ (resting - rest_mean) / denom)
    rest_cov = 0.75 * rest_cov + np.eye(6) * (0.25 * np.trace(rest_cov) / 6 + 0.035**2)
    return rest_mean, rest_cov, response_mean, response_cov, prototypes


def _expected_observation(z, variance):
    signal = np.exp(2. * z) * REFERENCE_POWER
    total = signal + 14. * variance
    norm_bias = (signal * variance + 5. * variance**2) / total**2
    expected = 0.5 * np.log(total / REFERENCE_POWER) - norm_bias
    derivative = (signal / total) * (1. - 2. * variance / total + 4. * norm_bias)
    return expected, derivative


def _recover(measured, noise_cov, coefficient_var, bias, prior_model, suppression_weight):
    rest_mean, rest_cov, response_mean, response_cov, prototypes = prior_model
    identity = np.tile(np.eye(6), (WINDOWS, 1))
    rest, response = rest_mean, response_mean
    target = measured.ravel() - bias
    # Linearize the interaction of the subject and response parameters.
    for _ in range(5):
        scale = np.exp(0.5 * rest)
        response_matrix = np.zeros((96, len(ACTIVE_INDEX)))
        response_matrix[ACTIVE_INDEX, np.arange(len(ACTIVE_INDEX))] = np.tile(scale, len(ACTIVE))
        resting_matrix = identity.copy()
        resting_matrix[ACTIVE_INDEX] *= (1. + 0.5 * np.tile(scale, len(ACTIVE)) * response)[:, None]
        clean = np.tile(rest, WINDOWS) + response_matrix @ response
        expected, slope = _expected_observation(clean, coefficient_var.ravel())
        resting_matrix *= slope[:, None]
        response_matrix *= slope[:, None]
        expected += resting_matrix @ (rest_mean - rest) + response_matrix @ (response_mean - response)
        rest_cross = rest_cov @ resting_matrix.T
        response_cross = response_cov @ response_matrix.T
        covariance = noise_cov + resting_matrix @ rest_cross + response_matrix @ response_cross
        factor = cho_factor(covariance, lower=True, check_finite=False)
        offsets = (target - expected)[:, None] - response_matrix @ prototypes
        correction = cho_solve(factor, offsets, check_finite=False)
        mixture = softmax(-0.5 * (offsets * correction).sum(axis=0) / 1.25)
        rest = np.clip(rest_mean + (rest_cross @ correction) @ mixture, -1.8, 1.8)
        component_response = response_mean[:, None] + prototypes + response_cross @ correction
        response = np.clip(component_response @ mixture, -2.5, 2.5)

    # Retain more of the measured excursion when attenuation would hide a
    # suppression. The adjustment depends on the posterior probability of it.
    projected = cho_solve(factor, response_cross.T, check_finite=False)
    variance = np.diag(response_cov) - (response_cross * projected.T).sum(axis=1)
    std = np.sqrt(np.maximum(variance, 1.e-8))[:, None]
    cut = (-0.35 - component_response) / std
    probability = ndtr(cut)
    density = np.exp(-0.5 * cut**2) / np.sqrt(2. * np.pi)
    weighted_tail = (component_response * probability - std * density) @ mixture
    suppression_weight = np.asarray(suppression_weight)[..., None]
    response = (response + suppression_weight * weighted_tail) / (
        1. + suppression_weight * (probability @ mixture)
    )
    response = np.clip(response, -2.5, 2.5)
    full_response = np.zeros((*response.shape[:-1], WINDOWS, 6))
    full_response[..., ACTIVE, :] = response.reshape(*response.shape[:-1], len(ACTIVE), 6)
    return rest, full_response


def _calibrate_suppression(measured, noise, variance, bias, response, resting):
    if len(response) < 12 or np.count_nonzero(response < -0.35) < 24:
        return 2.4
    candidates = np.array([1.2, 2.4, 4.8, 8.])
    deviations = []
    for i in range(len(response)):
        keep = np.arange(len(response)) != i
        prior = _response_prior(response[keep], resting[keep])
        _, estimates = _recover(measured[i], noise[i], variance[i], bias, prior, candidates)
        deviations.append(estimates - response[i])
    error = np.stack(deviations, axis=1)
    suppression = np.mean(error[:, response < -0.35]**2, axis=-1) / 0.102**2
    laterality = error[:, :, ACTIVE, :][..., [0, 3]] - error[:, :, ACTIVE, :][..., [2, 5]]
    lateral_loss = np.mean(laterality**2, axis=(1, 2, 3)) / 0.1045**2
    change = np.mean(np.diff(error, axis=2)**2, axis=(1, 2, 3)) / 0.058**2
    total = np.mean(error**2, axis=(1, 2, 3)) / 0.0585**2
    loss = suppression + 0.35 * (lateral_loss + change + total)
    loss += 0.015 * np.log2(candidates / 2.4)**2
    return candidates[loss.argmin()]


def _encode(rest, response, logp):
    """Account for the frozen causal filters when forming the observation grid."""
    gate = expit(6.)
    obs = np.exp(logp)
    target = response * np.exp(0.5 * rest[:, None])
    prior = rest.copy()
    scale_low = np.logaddexp(0., -2.6) + 0.001
    scale_diff = np.logaddexp(0., -1.65) + 0.001 - scale_low
    for iteration in range(8):
        state1 = prior.copy()
        state2 = np.zeros_like(prior)
        state3 = prior.copy()
        state4 = np.zeros_like(prior)
        p1 = p3 = np.exp(8.)
        p2 = p4 = np.exp(-4.)
        grid = np.empty_like(logp)
        static = np.zeros_like(prior)
        for t in range(WINDOWS):
            mix2 = expit(1.5 * np.abs(state2).sum(-1, keepdims=True) - 1.)
            mix4 = expit(1.5 * np.abs(state4).sum(-1, keepdims=True) - 1.)
            pred2 = (0.9 + 0.1 * mix2) * state2
            pred4 = (0.9 + 0.1 * mix4) * state4
            p2 = p2 * (scale_low + scale_diff * mix2)
            p4 = p4 * (scale_low + scale_diff * mix4)
            precision = obs[:, t]
            obs2 = precision * (gate * p1) / (precision + gate * p1 + 1.e-6) + 1.e-6
            obs3 = precision * (gate * p2) / (precision + gate * p2 + 1.e-6) + 1.e-6
            obs4 = precision * (gate * p3) / (precision + gate * p3 + 1.e-6) + 1.e-6
            value = gate * state3 + target[:, t] + p4 / obs4 * (target[:, t] - pred4)
            # Restrict the inferred clean reconstruction as well as the grid.
            low = gate * state3 - 3.7 - rest + p4 / obs4 * (-3.7 - rest - pred4)
            high = gate * state3 + 3.7 - rest + p4 / obs4 * (3.7 - rest - pred4)
            value = np.clip(np.clip(value, low, high), -5., 5.)
            grid[:, t] = value
            state4 = (obs4 * (value - gate * state3) + p4 * pred4) / (obs4 + p4)
            state3 = (obs3 * (value - gate * pred2) + p3 * state3) / (obs3 + p3)
            state2 = (obs2 * (value - gate * state1) + p2 * pred2) / (obs2 + p2)
            state1 = (precision * value + p1 * state1) / (precision + p1)
            p1, p2, p3, p4 = p1 + precision, p2 + obs2, p3 + obs3, p4 + obs4
            static += state3 / WINDOWS
        delta = rest - static
        if np.abs(delta).max() < 1.e-6 or iteration == 7:
            break
        prior = np.clip(prior + delta, -2., 2.)
    return grid[:, None].astype(np.float32), prior.astype(np.float32), logp.astype(np.float32)


def prepare(eeg, maps, calibration):
    cal_eeg, cal_maps, cal_c, cal_s = calibration
    with threadpool_limits(limits=1, user_api='blas'):
        cal_spectrum, cal_weight = _spectra(cal_eeg)
        spectrum, weight = _spectra(eeg)
        temporal = _calibrate_gains(cal_spectrum, cal_weight, cal_maps)
        cal_z, cal_noise, cal_var = _measure(cal_spectrum, cal_weight, cal_maps, temporal)
        observed, noise, coefficient_var = _measure(spectrum, weight, maps, temporal)
        truth = cal_s[:, None] + np.exp(0.5 * cal_s[:, None]) * cal_c
        cal_expected, _ = _expected_observation(truth.reshape(-1, 96), cal_var.reshape(-1, 96))
        residual = cal_z.reshape(-1, 96) - cal_expected
        cal_diagonal = np.diagonal(cal_noise, axis1=-2, axis2=-1)
        weights = 1. / (cal_diagonal + 0.012**2)
        bias = (weights * residual.clip(-0.35, 0.35)).reshape(-1, 6).sum(axis=0)
        bias /= weights.reshape(-1, 6).sum(axis=0)
        bias *= len(cal_s) / (len(cal_s) + 8.)
        # Calibrate the overall error level using the actual noise and map regime.
        standardized = np.abs(residual - np.tile(bias, WINDOWS)) / np.sqrt(cal_diagonal + 0.008**2)
        inflation = np.clip((np.median(standardized) / 0.6745)**2, 0.65, 4.)
        noise *= inflation
        noise[:, np.arange(96), np.arange(96)] += 0.009**2
        prior_model = _response_prior(cal_c, cal_s)
        bias = np.tile(bias, WINDOWS)
        cal_noise *= inflation
        cal_noise[:, np.arange(96), np.arange(96)] += 0.009**2
        suppression_weight = _calibrate_suppression(
            cal_z, cal_noise, cal_var, bias, cal_c, cal_s
        )
        recovered = [
            _recover(z, cov, var, bias, prior_model, suppression_weight)
            for z, cov, var in zip(observed, noise, coefficient_var)
        ]
        rest, response = (np.stack(items) for items in zip(*recovered))
        z = rest[:, None] + np.exp(0.5 * rest[:, None]) * response
        _, sensitivity = _expected_observation(z.reshape(-1, 96), coefficient_var.reshape(-1, 96))
        variance = np.diagonal(noise, axis1=-2, axis2=-1) / np.maximum(sensitivity, 0.05)**2
        log_precision = -np.log(variance.reshape(-1, WINDOWS, 6))
        # Pool precision over time so isolated contact failures do not abruptly
        # change the filter weights on an already interpolated trajectory.
        typical = np.median(log_precision, axis=1, keepdims=True)
        logp = np.clip(typical + np.clip(log_precision - typical, -0.75, 0.75), -7., 6.)
        return _encode(rest, response, logp)

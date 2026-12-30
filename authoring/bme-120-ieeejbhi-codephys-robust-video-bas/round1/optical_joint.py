"""Robust optical density and pulse fits on the acquisition clock."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.signal import hilbert
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits


def _solve(matrix, rhs):
    return cho_solve(cho_factor(matrix, check_finite=False), rhs, check_finite=False)


def _persistence(lag):
    kernel = np.diag(1 - lag)
    for frame in range(1, len(lag)):
        kernel[frame, :frame] = lag[frame] * kernel[frame - 1, :frame]
    return kernel


def _scale(residual, floor):
    return np.maximum(1.4826 * np.nanmedian(np.abs(residual), axis=0), floor)


def _site_fit(y, weights, drift, opponent, signal, tissue):
    samples, sites = y.shape
    basis = np.empty((sites, samples, drift.shape[1] + 2))
    basis[:, :, :-2] = drift
    basis[:, :, -2] = opponent.T
    basis[:, :, -1] = tissue[:, None] * signal
    transpose = basis.transpose(0, 2, 1)
    weighted = transpose * weights.T[:, None, :]
    gram = weighted @ basis
    rhs = (weighted @ y.T[..., None])[..., 0]
    gram[:, np.arange(gram.shape[1]), np.arange(gram.shape[1])] += 1e-5
    gram[:, -2, -2] += 0.8
    coef = np.linalg.solve(gram, rhs[..., None])[..., 0]
    beta = np.clip(coef[:, -2], -1, 1)
    gain = np.clip(coef[:, -1], 0, 16) * tissue
    # Refit the baseline and drift after applying the physical bounds.
    adjusted = y - opponent * beta - signal[:, None] * gain
    dc = np.linalg.solve(gram[:, :-2, :-2],
                         weighted[:, :-2] @ adjusted.T[..., None])[..., 0]
    nuisance = drift @ dc.T + opponent * beta
    return nuisance, gain



def _joint_site_fit(y, weights, spatial, drift, opponent, signal, tissue, nuisance, gain):
    n, sites = y.shape
    basis = np.empty((sites, n, drift.shape[1] + 2))
    basis[:, :, :-2] = drift
    basis[:, :, -2] = opponent.T
    basis[:, :, -1] = tissue[:, None] * signal
    transpose = basis.transpose(0, 2, 1)
    dimensions = basis.shape[-1]
    projection = spatial.T[None] * weights[:, None, :]
    frame_gram = projection @ spatial + 1e-6 * np.eye(spatial.shape[1])

    def residual(values):
        fit = np.linalg.solve(frame_gram, projection @ values[..., None])[..., 0]
        return weights * (values - fit @ spatial.T)

    # The marginal site Gram is an inexpensive preconditioner for the joint
    # problem. The operator projects out the six lighting terms at each frame.
    weighted = transpose * weights.T[:, None, :]
    gram = weighted @ basis
    ridge = np.full((sites, dimensions), 0.015)
    ridge[:, -2] = 0.8
    diagonal = np.arange(dimensions)
    gram[:, diagonal, diagonal] += ridge
    inverse = np.linalg.inv(gram)
    regular = ridge.reshape(-1)

    def adjoint(values):
        return (transpose @ values.T[..., None]).reshape(-1)

    def predict(coef):
        return (basis @ coef.reshape(sites, dimensions, 1))[..., 0].T

    size = sites * dimensions
    operator = LinearOperator((size, size),
                              matvec=lambda v: adjoint(residual(predict(v))) + regular * v)
    preconditioner = LinearOperator((size, size),
                                   matvec=lambda v: (inverse @ v.reshape(sites, dimensions, 1)).ravel())
    baseline = np.linalg.lstsq(drift, nuisance, rcond=None)[0].T
    prior = np.column_stack((baseline, np.zeros(sites), gain)).ravel()
    coef, _ = cg(operator, adjoint(residual(y)) + regular * prior, x0=prior,
                 M=preconditioner, rtol=2e-5, maxiter=65)
    coef = coef.reshape(sites, dimensions)
    beta = coef[:, -2].clip(-1, 1)
    gains = coef[:, -1].clip(0, 16) * tissue
    fitted_nuisance = drift @ coef[:, :-2].T + opponent * beta
    return fitted_nuisance, gains

def _frame_fit(y, weights, spatial, gain):
    design = np.column_stack((spatial, gain))
    weighted = design.T[None, :, :] * weights[:, None, :]
    gram = weighted @ design
    rhs = (weighted @ y[..., None])[..., 0]
    gram[:, np.arange(7), np.arange(7)] += 1e-6
    result = np.linalg.solve(gram, rhs[..., None])[..., 0]
    # Profile out the lighting field to get the pulse observation precision.
    cross = np.linalg.solve(gram[:, :6, :6], gram[:, :6, 6, None])[..., 0]
    precision = np.maximum(gram[:, 6, 6] - (gram[:, 6, :6] * cross).sum(axis=1), 0)
    return result[:, :6] @ spatial.T, result[:, 6], precision


def _weights(residual, present, floor, shape, cutoff):
    scale = _scale(np.where(present, residual, np.nan), floor)
    relative = residual / (cutoff * scale)
    return shape * present / (scale**2 * (1 + relative**4))


def _pulse_fit(observed, precision, kernel, drift=None, refine=True):
    n = observed.size
    frames = np.arange(n)
    normal = kernel.T * precision @ kernel
    rhs = kernel.T @ (precision * observed)
    identity = np.eye(n)
    typical = max(np.median(precision[precision > 1e-5]), 1e-5)
    diff = np.diff(identity, n=3, axis=0)
    initial_curve = _solve(normal + typical * (1.1 * (diff.T @ diff) + 1e-5 * identity), rhs)
    if not refine:
        return initial_curve

    spectrum = abs(np.fft.rfft(np.hanning(n) * initial_curve, n=4096))
    bins = np.fft.rfftfreq(4096, 1 / 30)
    band = (bins >= 0.60) & (bins <= 3.15)
    frequency = bins[band][np.argmax(spectrum[band])]
    # Reflection is used only to initialize phase near the endpoints.
    extension = np.pad(initial_curve - initial_curve.mean(), 120, mode="reflect")
    frequencies = np.fft.rfftfreq(len(extension), 1 / 30)
    width = np.clip(0.30 * frequency, 0.21, 0.59)
    analytic = hilbert(np.fft.irfft(
        np.fft.rfft(extension) * np.exp(-0.5 * ((frequencies - frequency) / width)**4),
        n=len(extension)))[120:-120]
    phase_init = np.unwrap(np.angle(analytic))
    phase_init = gaussian_filter1d(phase_init - frames * (2 * np.pi * frequency / 30),
                                   5, mode="nearest") + frames * (2 * np.pi * frequency / 30)

    phase_basis = CubicSpline(np.linspace(0, n - 1, 11), np.eye(11),
                             bc_type="natural")(frames)
    env = CubicSpline(np.linspace(0, n - 1, 7), np.eye(7),
                      bc_type="natural")(frames)
    phase_coef = np.linalg.lstsq(phase_basis, phase_init, rcond=None)[0]
    env_diff = np.diff(np.eye(env.shape[1]), n=2, axis=0)
    phase_diff = np.diff(np.eye(phase_basis.shape[1]), n=2, axis=0)
    harmonics = np.arange(2, 6)
    drift_weighted = drift.T * precision
    drift_gram = drift_weighted @ drift + typical * 0.035 * np.eye(drift.shape[1])
    cross_drift = drift_weighted @ kernel
    weighted_rhs = (rhs - cross_drift.T @ _solve(drift_gram, drift_weighted @ observed)) / typical
    weighted_normal = (normal - cross_drift.T @ _solve(drift_gram, cross_drift)) / typical
    smooth = env_diff.T @ env_diff
    penalties = [0.3 * smooth]
    penalties.extend(8.0 * smooth + (0.12 * order**2) * np.eye(len(smooth))
                     for order in np.repeat(harmonics, 2))
    size = len(penalties) * env.shape[1] + 1
    regular = np.eye(size) * 0.0001
    for index, block in enumerate(penalties):
        section = slice(index * len(smooth), (index + 1) * len(smooth))
        regular[section, section] += block
    phase_penalty = 1.1 * phase_diff.T @ phase_diff
    phase = phase_basis @ phase_coef

    def fit_at(angle):
        trig = np.column_stack((np.cos(angle), np.column_stack([
            function(order * angle) for order in harmonics
            for function in (np.cos, np.sin)])))
        basis = np.column_stack(((trig[:, :, None] * env[:, None, :]).reshape(n, -1),
                                 np.ones(n)))
        product = basis.T @ weighted_normal
        matrix = product @ basis + regular
        coefficients = _solve(matrix, basis.T @ weighted_rhs)
        curve = basis @ coefficients
        loss = (curve @ (weighted_normal @ curve - 2 * weighted_rhs)
                + coefficients @ regular @ coefficients)
        return curve, loss, coefficients, basis, product, matrix

    result = fit_at(phase)
    for _ in range(14):
        curve, loss, coefficients, basis, product, matrix = result
        amplitude = env @ coefficients[:-1].reshape(-1, env.shape[1]).T
        derivative = -amplitude[:, 0] * np.sin(phase)
        for index, order in enumerate(harmonics):
            derivative += order * (-amplitude[:, 1 + 2 * index] * np.sin(order * phase)
                                   + amplitude[:, 2 + 2 * index] * np.cos(order * phase))
        jacobian = derivative[:, None] * phase_basis
        cross = product @ jacobian
        hessian = jacobian.T @ weighted_normal @ jacobian - cross.T @ _solve(matrix, cross)
        gradient = jacobian.T @ (weighted_rhs - weighted_normal @ curve)
        step = _solve(hessian + phase_penalty + 0.02 * np.eye(len(phase_coef)),
                      gradient - phase_penalty @ phase_coef)
        step /= max(1, 2 * abs(step).max())
        if abs(step).max() < 0.0004:
            break
        old_loss = loss + phase_coef @ phase_penalty @ phase_coef
        for fraction in (1, 0.5, 0.25, 0.125):
            proposed = phase_coef + fraction * step
            angle = phase_basis @ proposed
            trial = fit_at(angle)
            if trial[1] + proposed @ phase_penalty @ proposed < old_loss:
                phase_coef, phase, result = proposed, angle, trial
                break
        else:
            break
    curve = result[0]
    # A residual correction lets the measurements retain structure outside
    # the harmonic fit while fading to the fitted pulse in missing intervals.
    correction = _solve(weighted_normal + 7.0 * (diff.T @ diff) + 3.5 * identity,
                        weighted_rhs - weighted_normal @ curve)
    return curve + correction


def _standardize(x):
    x = x - x.mean()
    return x / max(x.std(), 1e-8)


def measure(rgb, reference, response, lag):
    with threadpool_limits(limits=1, user_api="blas"):
        return _measure(rgb, reference, response, lag)


def _measure(rgb, reference, response, lag):
    n = len(rgb)
    tissue = ~reference.ravel()
    available = np.isfinite(rgb[:, 0, 0, 0])
    time = np.arange(n)
    if available.sum() < 8:
        wave = np.sin(2 * np.pi * time / 30)
        traces = np.broadcast_to(wave[:, None, None], (n, 8, 8)).copy()
        return traces, np.full((8, 8), -12.0)

    rgb = rgb.reshape(n, 64, 3).astype(np.float64)
    density = -1000 * np.log(np.maximum(rgb, 1 / 4095))
    density -= np.nanmedian(density, axis=0)
    color = np.column_stack((response, [1, 0, -1], np.ones(3)))
    coordinates = density @ np.linalg.pinv(color).T
    pulse_color, opponent, achromatic = coordinates.transpose(2, 0, 1)
    for plane in (pulse_color, opponent, achromatic):
        for site in range(64):
            plane[~available, site] = np.interp(time[~available], time[available],
                                               plane[available, site])

    axis = np.linspace(-1, 1, 8)
    row, col = np.meshgrid(axis, axis, indexing="ij")
    spatial = np.column_stack([v.ravel() for v in
                              (np.ones_like(row), row, col, row**2, row * col, col**2)])
    spatial = np.linalg.qr(spatial)[0]
    kernel = _persistence(lag)
    # Slow per-tile terms live in the same recorded domain as the observations.
    slow = np.cos(np.pi * (time[:, None] + 0.5) * np.arange(12) / n)
    drift = np.linalg.qr(kernel @ slow)[0]

    def artifacts(plane):
        detail = plane - median_filter(plane, size=(19, 1), mode="nearest")
        detail -= np.median(detail, axis=1, keepdims=True)
        level = plane - np.median(plane, axis=1, keepdims=True)
        level -= np.median(level, axis=0)
        level_ratio = np.abs(level) / _scale(level, 1.0)
        detail_ratio = np.abs(detail) / _scale(detail, 0.5)
        maximum = maximum_filter1d(np.maximum(level_ratio, detail_ratio), 7, axis=0)
        return (1 / (1 + (detail_ratio / 5)**6)
                / (1 + (level_ratio / 5)**6)
                / (1 + (maximum / 7)**8))

    quality = artifacts(achromatic) * artifacts(opponent)
    present = np.broadcast_to(available[:, None], (n, 64))
    # Use a short symmetric low-pass for the opponent regressors. Downweight
    # samples affected by color mixing before smoothing through them.
    opponent_weights = quality * present
    numerator = gaussian_filter1d(opponent * opponent_weights, 0.72, axis=0)
    denominator = gaussian_filter1d(opponent_weights, 0.72, axis=0)
    opponent = np.divide(numerator, denominator, out=opponent.copy(), where=denominator > 1e-5)
    quant = 1000 / (4095 * np.sqrt(12) * np.nanmedian(rgb, axis=0))
    floor = np.maximum(0.12, np.sqrt((quant**2) @ np.linalg.pinv(color)[0]**2))
    ref = ~tissue
    ref_spatial = spatial[ref]
    signal = np.zeros(n)
    shape = quality * present
    weights = shape / floor**2
    # Start from the passive patches. Subsequent fits use the tissue sites too,
    # with a pulse term so that tissue can support the lighting estimate.
    nuisance, _ = _site_fit(pulse_color, weights, drift, opponent, signal, tissue)
    lighting = np.zeros_like(pulse_color)
    for _ in range(5):
        ref_weights = weights[:, ref]
        projection = ref_spatial.T[None] * ref_weights[:, None, :]
        gram = projection @ ref_spatial + 1e-6 * np.eye(6)
        coef = np.linalg.solve(gram, projection @
                               (pulse_color - nuisance)[:, ref, None])[..., 0]
        lighting = coef @ spatial.T
        nuisance, _ = _site_fit(pulse_color - lighting, weights, drift, opponent, signal, tissue)
        residual = pulse_color - lighting - nuisance
        weights = _weights(residual, present, floor, quality, 2.8)
    # A robust rank-one initialization limits the effect of severely occluded
    # patches and avoids letting a single high-amplitude patch define the pulse.
    residual = pulse_color - lighting - nuisance
    residual[~available] = 0
    bulk = residual[:, tissue]
    magnitude = _scale(bulk, 0.4)
    bulk = np.clip(bulk / magnitude, -2.6, 2.6) * quality[:, tissue]
    u, _, _ = np.linalg.svd(bulk, full_matrices=False)
    recorded = u[:, 0]
    if np.median(recorded @ bulk) < 0:
        recorded = -recorded
    wave = _standardize(_pulse_fit(recorded, available.astype(float), kernel, refine=False))
    if wave.std() < 0.5:
        wave = np.sin(2 * np.pi * time / 30) * np.sqrt(2)
    signal = kernel @ wave
    _, gain = _site_fit(pulse_color - lighting, shape / floor**2, drift, opponent, signal, tissue)
    gain = np.maximum(gain, 0.08 * tissue)
    for iteration in range(18):
        residual = pulse_color - lighting - nuisance - signal[:, None] * gain
        weights = _weights(residual, present, floor, quality, 3.3 if iteration < 8 else 4)
        if iteration in (3, 6, 9, 12, 15, 17):
            nuisance, gain = _joint_site_fit(pulse_color, weights, spatial, drift,
                                             opponent, signal, tissue, nuisance, gain)
        else:
            nuisance, gain = _site_fit(pulse_color - lighting, weights, drift, opponent, signal, tissue)
        lighting, recorded, precision = _frame_fit(pulse_color - nuisance, weights, spatial, gain)
        if np.max(precision) < 1e-4:
            break
        model = iteration >= 4
        candidate = _standardize(_pulse_fit(recorded, precision, kernel, drift, refine=model))
        if candidate.std() > 0.5:
            wave = candidate
            signal = kernel @ wave
    # Finish with gains on the same standardized scale as the waveform.
    for _ in range(4):
        residual = pulse_color - lighting - nuisance - signal[:, None] * gain
        weights = _weights(residual, present, floor, quality, 4)
        nuisance, gain = _joint_site_fit(pulse_color, weights, spatial, drift,
                                         opponent, signal, tissue, nuisance, gain)
        lighting, _, _ = _frame_fit(pulse_color - nuisance - signal[:, None] * gain,
                                      weights, spatial, np.zeros_like(gain))
    fraction = np.clip(gain / 12, 1e-7, 1 - 1e-7)
    logits = np.log(fraction / (1 - fraction)).reshape(8, 8)
    # The common pulse occupies the passive reference channels. Tissue channels
    # hold the per-tile component estimated by the same regression.
    traces = wave[:, None] * np.where(tissue, gain, 1)
    return traces.reshape(n, 8, 8), logits

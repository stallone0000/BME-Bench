import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit


def EA_online(x, R, sample_num):
    """
    Parameters
    ----------
    x : numpy array
        sample of shape (num_channels, num_time_samples)
    R : numpy array
        current reference matrix (num_channels, num_channels)
    sample_num: int
        previous number of samples used to calculate R

    Returns
    ----------
    refEA : numpy array
        data of shape (num_channels, num_channels)
    """

    cov = np.cov(x)
    refEA = (R * sample_num + cov) / (sample_num + 1)
    return refEA


# The sine and cosine coordinates are orthonormal in sample space.
_BAND = slice(16, 161)
_GAIN_MIN, _GAIN_MAX = 0.5, 1.55


def _to_band(signal):
    scale = np.sqrt(signal.shape[-1] / 2)
    band = np.fft.rfft(signal, axis=-1)[:, _BAND].T / scale
    return np.stack((band.real, band.imag), axis=-1)


def _from_band(coefficients, length):
    spectrum = np.zeros((coefficients.shape[1], length // 2 + 1), complex)
    spectrum[:, _BAND] = (coefficients[..., 0] + 1j * coefficients[..., 1]).T
    return np.fft.irfft(spectrum, n=length, axis=-1) * np.sqrt(length / 2)


def _electronics_prior(knots):
    # Weak penalties make unobserved knots follow their observed neighbors.
    # The likelihood dominates these penalties where a trace is available.
    difference = np.diff(np.eye(knots), axis=0)
    smoothness = difference.T @ difference
    precision = np.kron(np.diag([3., 6., 6.]), smoothness)
    precision += np.diag(np.repeat([7., 8., 8.], knots))
    center = np.repeat([1., 0., 0.], knots)
    return precision, center


def _initial_electronics(y, valid, design, sigma, precision, center):
    # Second differences retain the pilot while attenuating most scalp power.
    # Use only complete stencils, and retain raw samples to fit slow witnesses.
    diff_valid = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    diff_design = np.diff(design, n=2, axis=1)
    diff_y = np.diff(y, n=2, axis=1)
    coefficients = np.broadcast_to(center, (y.shape[0], center.size)).copy()
    knots = center.size // 3
    for _ in range(7):
        lhs = precision[None, ...]
        rhs = (precision @ center)[None, :, None]
        for observed, available, regressors, floor in (
            (y, valid, design, sigma),
            (diff_y, diff_valid, diff_design, np.sqrt(6.) * sigma),
        ):
            residual = observed - (regressors @ coefficients[..., None])[..., 0]
            scale = _residual_scale(residual, available, floor)
            inflation = np.maximum(1., np.abs(residual) / (1.8 * scale))
            weights = available / (scale**2 * inflation)
            transpose = regressors.transpose(0, 2, 1) * weights[:, None, :]
            lhs = lhs + transpose @ regressors
            rhs = rhs + transpose @ observed[..., None]
        coefficients = np.linalg.solve(lhs, rhs)[..., 0]
        coefficients[:, :knots] = coefficients[:, :knots].clip(_GAIN_MIN, _GAIN_MAX)
    return coefficients


def _residual_scale(residual, valid, sigma):
    scale = np.ma.median(np.ma.array(np.abs(residual), mask=~valid), axis=1)
    return np.maximum(sigma, 1.4826 * scale.filled(0)[:, None])


def _clean_probability(standardized, valid):
    # A transient can have small residuals near zero crossings. Nearby large
    # residuals provide evidence of a burst even at those samples.
    large = valid & (np.abs(standardized) > 3.3)
    nearby = gaussian_filter1d(large.astype(float), 4., axis=1)
    support = gaussian_filter1d(valid.astype(float), 4., axis=1)
    fraction = nearby / np.maximum(support, 0.35)
    evidence = np.clip(18. * (fraction - 0.10), 0., 8.)
    return expit(7.5 - 0.5 * standardized**2 - evidence)


def _studentized_residual(residual, sigma, modes, gain, previous_weights, precision):
    # Account for part of the sensor noise already fitted by the band-limited
    # reconstruction. The fit has more leverage where few contacts survive.
    data_precision = (gain**2 * previous_weights).T
    local = gaussian_filter1d(data_precision, 5., axis=0, mode="wrap")
    gram = (modes.T[None, ...] * local[:, None, :]) @ modes
    covariance = np.zeros_like(gram)
    for group in np.array_split(precision, 6):
        covariance += len(group) * np.linalg.inv(gram + group.mean(axis=0))
    variance = np.sum((modes @ covariance) * modes, axis=2).T
    leverage = (2. / gain.shape[1]) * gain**2 * previous_weights * variance
    return residual / (sigma * np.sqrt(1. - leverage.clip(0., 0.65)))


def _spectral_precision(coefficients, noise_floor):
    # Local spectral covariance preserves shared rhythms across modes. A
    # broader estimate and a noise floor keep weaker frequencies identifiable.
    covariance = coefficients @ coefficients.transpose(0, 2, 1) / 2
    narrow = gaussian_filter1d(covariance, 1.25, axis=0)
    broad = gaussian_filter1d(covariance, 9., axis=0)
    average = covariance.mean(axis=0)
    prior = 0.90 * narrow + 0.09 * broad + 0.01 * average
    prior += noise_floor * np.eye(coefficients.shape[1])
    return np.linalg.inv(prior)


def _adapt_gain_prior(electronics, nuisance_inverse, precision, center, knots):
    # Learn which neighboring gain knots predict each other from the contacts
    # with pilot evidence. Extrapolation through contact loss then uses the
    # same degree of smoothness as the observed gain curves in this window.
    gain = electronics[:, :knots]
    variance = np.diagonal(nuisance_inverse, axis1=1, axis2=2)[:, :knots]
    confidence = np.clip(1. - variance / 0.025, 0., 1.)
    total = confidence.sum()
    if total < 2 * knots:
        return precision, center

    mean = (gain * confidence).sum() / total
    mean_at_knot = ((gain * confidence).sum(axis=0) + 5 * mean)
    mean_at_knot /= confidence.sum(axis=0) + 5
    deviations = gain - mean_at_knot
    marginal = max(0.007, ((deviations**2 - variance) * confidence).sum() / total)
    covariance = np.eye(knots) * marginal
    for lag in range(1, knots):
        pairs = confidence[:, lag:] * confidence[:, :-lag]
        product = deviations[:, lag:] * deviations[:, :-lag]
        moment = (pairs * product).sum() / (pairs.sum() + 12)
        row = np.arange(knots - lag)
        covariance[row, row + lag] = covariance[row + lag, row] = moment
    values, vectors = np.linalg.eigh(covariance)
    minimum = 0.15 * marginal + 0.002
    gain_precision = (vectors / np.maximum(values, minimum)) @ vectors.T
    precision = precision.copy()
    precision[:knots, :knots] = gain_precision
    center = center.copy()
    center[:knots] = mean_at_knot
    return precision, center


def _joint_update(modes, gain, residual, weights, design, electronics,
                  electronics_precision, center, coefficients, spectral_precision):
    """Solve a Gauss–Newton step, eliminating the per-contact electronics."""
    length = residual.shape[1]
    shape = coefficients.shape
    knots = center.size // 3
    weighted_design = (design * weights[..., None]).transpose(0, 2, 1).copy()
    nuisance_gradient = (electronics - center) @ electronics_precision
    descent = (weighted_design @ residual[..., None])[..., 0] - nuisance_gradient
    gains = electronics[:, :knots]
    gain_descent = descent[:, :knots]
    fixed = np.zeros_like(electronics, dtype=bool)
    hit_lower_bound = (gains <= _GAIN_MIN) & (gain_descent < 0)
    hit_upper_bound = (gains >= _GAIN_MAX) & (gain_descent > 0)
    fixed[:, :knots] = hit_lower_bound | hit_upper_bound
    free = ~fixed
    weighted_design *= free[..., None]
    nuisance_precision = weighted_design @ design + electronics_precision
    nuisance_precision *= free[:, None, :] & free[:, :, None]
    nuisance_precision += fixed[..., None] * np.eye(center.size)
    nuisance_inverse = np.linalg.inv(nuisance_precision)
    weighted_inverse = nuisance_inverse @ weighted_design
    nuisance_gradient *= free

    def nuisance_step(signal):
        return (weighted_inverse @ signal[..., None])[..., 0]

    def forward(vector):
        return gain * (modes @ _from_band(vector, length))

    def adjoint(signal):
        return _to_band(modes.T @ (gain * weights * signal))

    # Apply the Schur complement through FFTs and small per-contact solves.
    def matvec(vector):
        vector = vector.reshape(shape)
        signal = forward(vector)
        fitted = (design @ nuisance_step(signal)[..., None])[..., 0]
        return (adjoint(signal - fitted) + spectral_precision @ vector).ravel()

    nuisance_rhs = nuisance_step(residual)
    nuisance_rhs -= (nuisance_inverse @ nuisance_gradient[..., None])[..., 0]
    right = adjoint(residual - (design @ nuisance_rhs[..., None])[..., 0])
    right -= spectral_precision @ coefficients

    mean_precision = (modes.T * (weights * gain**2).mean(axis=1)) @ modes
    preconditioner = np.linalg.inv(mean_precision + spectral_precision)

    def precondition(vector):
        return (preconditioner @ vector.reshape(shape)).ravel()

    system = LinearOperator((coefficients.size, coefficients.size), matvec=matvec, dtype=np.float64)
    inverse = LinearOperator(system.shape, matvec=precondition, dtype=np.float64)
    delta, _ = cg(system, right.ravel(), M=inverse, rtol=2e-6, maxiter=360)
    delta = delta.reshape(shape)
    return delta, nuisance_rhs - nuisance_step(forward(delta)), nuisance_inverse


def recover(y, valid, modes, pilot, aux, basis, sigma):
    """Fit one window in the scalp and electronics subspaces."""
    knots = basis.shape[0]
    sigma = np.maximum(sigma, 1e-4)
    design = (np.vstack((pilot, aux))[:, None, :] * basis).reshape(3 * knots, -1).T
    design = np.broadcast_to(design, (y.shape[0],) + design.shape)
    precision, center = _electronics_prior(knots)
    electronics = _initial_electronics(y, valid, design, sigma, precision, center)

    residual = y - (design @ electronics[..., None])[..., 0]
    signal_scale = np.median(_residual_scale(residual, valid, sigma))
    spectral_precision = np.broadcast_to(
        np.eye(modes.shape[1]) / (2 * signal_scale**2),
        (_BAND.stop - _BAND.start, modes.shape[1], modes.shape[1]),
    )
    coefficients = np.zeros(spectral_precision.shape[:2] + (2,))
    noise_floor = 0.6 * np.median(sigma)**2
    weights = valid / sigma**2

    # Move from a convex robust loss to stronger outlier rejection once
    # the pilot and the scalp field are close enough to separate bursts.
    robust = np.ones_like(y)
    for iteration in range(23):
        gain = electronics[:, :knots] @ basis
        x = modes @ _from_band(coefficients, y.shape[1])
        residual = y - gain * x - (design @ electronics[..., None])[..., 0]
        if iteration < 4:
            scale = _residual_scale(residual, valid, sigma)
            cutoff = np.maximum(2. * sigma, 0.85 * scale)
            robust = 1 / np.maximum(1., np.abs(residual) / cutoff)
        elif iteration < 9:
            robust = 1 / (1 + (residual / (2.4 * sigma))**2)
        else:
            standardized = _studentized_residual(
                residual, sigma, modes, gain, weights * robust, spectral_precision
            )
            robust = _clean_probability(standardized, valid)

        if iteration in (3, 6, 10, 15, 19):
            spectral_precision = _spectral_precision(coefficients, noise_floor)

        jacobian = design.copy()
        jacobian[:, :, :knots] += x[..., None] * basis.T
        delta, nuisance_delta, nuisance_inverse = _joint_update(
            modes, gain, residual, weights * robust, jacobian,
            electronics, precision, center, coefficients, spectral_precision,
        )
        coefficients += delta
        electronics += nuisance_delta
        electronics[:, :knots] = electronics[:, :knots].clip(_GAIN_MIN, _GAIN_MAX)
        if iteration == 10:
            precision, center = _adapt_gain_prior(
                electronics, nuisance_inverse, precision, center, knots
            )

    x = modes @ _from_band(coefficients, y.shape[1])
    peak = np.max(np.abs(x))
    if peak > 100.:
        # A uniform rescaling keeps both projections intact.
        x *= np.nextafter(100., 0.) / peak
    return x, electronics[:, :knots] @ basis


class Stream:
    def __init__(self):
        self.R = np.zeros((20, 20))
        self.n = 0

    def step(self, packet):
        x, gain = recover(**packet)
        self.R = EA_online(x, self.R, self.n)
        self.n += 1
        eigenvalues, eigenvectors = np.linalg.eigh(self.R + np.eye(self.R.shape[0]))
        whitening = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
        return x, gain, whitening @ x

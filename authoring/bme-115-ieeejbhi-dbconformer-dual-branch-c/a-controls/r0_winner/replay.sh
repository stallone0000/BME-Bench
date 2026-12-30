set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path
p = Path('decoder.py')
p.write_text(p.read_text().replace('return x_fused, out', 'return x_temporal, attn_weights.squeeze(-1), out'))
PY
cat > /tmp/recovery_code <<'EOF'

# The sine and cosine coordinates are orthonormal in sample space.
_BAND = slice(16, 161)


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
    precision = np.kron(np.diag([3., 5., 5.]), smoothness)
    precision += np.diag(np.repeat([0.15, 0.5, 0.5], knots))
    center = np.repeat([1., 0., 0.], knots)
    return precision, center


def _initial_electronics(y, valid, design, sigma, precision, center):
    coefficients = np.broadcast_to(center, (y.shape[0], center.size)).copy()
    for _ in range(7):
        residual = y - (design @ coefficients[..., None])[..., 0]
        scale = _residual_scale(residual, valid, sigma)
        weights = valid / sigma**2
        weights = weights / np.maximum(1., np.abs(residual) / (1.8 * scale))
        transpose = design.transpose(0, 2, 1) * weights[:, None, :]
        right = transpose @ y[..., None] + (precision @ center)[:, None]
        coefficients = np.linalg.solve(transpose @ design + precision, right)[..., 0]
        coefficients[:, :center.size // 3] = coefficients[:, :center.size // 3].clip(0.48, 1.57)
    return coefficients


def _residual_scale(residual, valid, sigma):
    scale = np.ma.median(np.ma.array(np.abs(residual), mask=~valid), axis=1)
    return np.maximum(sigma, 1.4826 * scale.filled(0)[:, None])


def _spectral_precision(coefficients, noise_floor):
    # Local spectral covariance preserves shared rhythms across modes. A
    # broader estimate and a noise floor keep weaker frequencies identifiable.
    covariance = coefficients @ coefficients.transpose(0, 2, 1) / 2
    narrow = gaussian_filter1d(covariance, 2., axis=0)
    broad = gaussian_filter1d(covariance, 9., axis=0)
    average = covariance.mean(axis=0)
    prior = 0.83 * narrow + 0.14 * broad + 0.03 * average
    prior += noise_floor * np.eye(coefficients.shape[1])
    return np.linalg.inv(prior)


def _joint_update(y, modes, gain, residual, weights, design,
                  electronics, electronics_precision, center, coefficients,
                  spectral_precision):
    channels, length = y.shape
    shape = coefficients.shape
    weighted_design = (design * weights[..., None]).transpose(0, 2, 1).copy()
    nuisance_precision = weighted_design @ design + electronics_precision
    nuisance_inverse = np.linalg.inv(nuisance_precision)
    weighted_inverse = nuisance_inverse @ weighted_design
    nuisance_gradient = (electronics - center) @ electronics_precision

    def nuisance_step(signal):
        return (weighted_inverse @ signal[..., None])[..., 0]

    def forward(vector):
        return gain * (modes @ _from_band(vector, length))

    def adjoint(signal):
        return _to_band(modes.T @ (gain * weights * signal))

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

    system = LinearOperator((coefficients.size, coefficients.size), matvec=matvec)
    inverse = LinearOperator(system.shape, matvec=precondition)
    delta, _ = cg(system, right.ravel(), M=inverse, rtol=2e-6, maxiter=240)
    delta = delta.reshape(shape)
    return delta, nuisance_rhs - nuisance_step(forward(delta))


def recover(y, valid, modes, pilot, aux, basis, sigma):
    """Fit one window in the scalp and electronics subspaces."""
    knots = basis.shape[0]
    design = (np.vstack((pilot, aux))[:, None, :] * basis).reshape(3 * knots, -1).T
    design = np.broadcast_to(design, (y.shape[0],) + design.shape)
    precision, center = _electronics_prior(knots)
    electronics = _initial_electronics(y, valid, design, sigma, precision, center)

    residual = y - (design @ electronics[..., None])[..., 0]
    signal_scale = np.median(_residual_scale(residual, valid, sigma))
    spectral_precision = np.broadcast_to(
        np.eye(modes.shape[1]) / (12 * signal_scale**2),
        (_BAND.stop - _BAND.start, modes.shape[1], modes.shape[1]),
    )
    coefficients = np.zeros(spectral_precision.shape[:2] + (2,))
    noise_floor = 0.6 * np.median(sigma)**2
    weights = valid / sigma**2

    for iteration in range(11):
        gain = electronics[:, :knots] @ basis
        x = modes @ _from_band(coefficients, y.shape[1])
        residual = y - gain * x - (design @ electronics[..., None])[..., 0]
        if iteration < 3:
            scale = _residual_scale(residual, valid, sigma)
            robust = 1 / np.maximum(1., np.abs(residual) / (2.3 * scale))
        else:
            scale = sigma if iteration >= 6 else _residual_scale(residual, valid, sigma)
            robust = expit(9. - 0.5 * (residual / scale)**2)

        if iteration in (3, 6, 9):
            spectral_precision = _spectral_precision(coefficients, noise_floor)

        jacobian = design.copy()
        jacobian[:, :, :knots] += x[..., None] * basis.T
        delta, nuisance_delta = _joint_update(
            y, modes, gain, residual, weights * robust, jacobian,
            electronics, precision, center, coefficients, spectral_precision,
        )
        coefficients += delta
        electronics += nuisance_delta
        electronics[:, :knots] = electronics[:, :knots].clip(0.48, 1.57)

    x = modes @ _from_band(coefficients, y.shape[1])
    x *= min(1., 100. / max(100., np.max(np.abs(x))))
    return x, electronics[:, :knots] @ basis

EOF
python3 - <<'PY'
from pathlib import Path
p = Path('alignment.py')
s = p.read_text()
s = s.replace('import numpy as np', 'import numpy as np\nfrom scipy.ndimage import gaussian_filter1d\nfrom scipy.sparse.linalg import LinearOperator, cg\nfrom scipy.special import expit')
start = s.index('\ndef recover')
end = s.index('\nclass Stream')
s = s[:start] + Path('/tmp/recovery_code').read_text() + s[end:]
s = s.replace('        # Complete the online transform.\n        return x, gain, x.copy()', '''        eigenvalues, eigenvectors = np.linalg.eigh(self.R + np.eye(self.R.shape[0]))
        whitening = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
        return x, gain, whitening @ x''')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v1.py
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text().replace('(12 * signal_scale**2)', '(2 * signal_scale**2)').replace('range(11)', 'range(18)').replace('iteration < 3', 'iteration < 8').replace('2.3 * scale','np.maximum(2. * sigma, 0.85 * scale)').replace('scale = sigma if iteration >= 6 else _residual_scale(residual, valid, sigma)\n            robust = expit(9. - 0.5 * (residual / scale)**2)', '''standardized = residual / sigma
            if iteration < 12:
                robust = 1 / (1 + (standardized / 2.7)**2)
            else:
                robust = expit(9. - 0.5 * standardized**2)''').replace('iteration in (3, 6, 9)', 'iteration in (3, 6, 9, 13, 16)')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v2.py
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text().replace('[3., 5., 5.]','[3., 6., 6.]').replace('[0.15, 0.5, 0.5]', '[7., 8., 8.]')
s=s.replace('''            else:
                robust = expit(9. - 0.5 * standardized**2)''','''            else:
                robust = _clean_probability(standardized, valid)''')
i=s.index('\ndef _spectral_precision')
s=s[:i]+'''
def _clean_probability(standardized, valid):
    # A transient can have small residuals near zero crossings. Nearby large
    # residuals provide evidence of a burst even at those samples.
    large = valid & (np.abs(standardized) > 3.3)
    nearby = gaussian_filter1d(large.astype(float), 4., axis=1)
    support = gaussian_filter1d(valid.astype(float), 4., axis=1)
    fraction = nearby / np.maximum(support, 0.35)
    evidence = np.clip(18. * (fraction - 0.10), 0., 8.)
    return expit(7.5 - 0.5 * standardized**2 - evidence)

'''+s[i:]
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v3.py
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text().replace('range(18)', 'range(23)').replace('iteration < 8', 'iteration < 4').replace('iteration < 12', 'iteration < 9').replace('robust = 1 / (1 + (standardized / 2.7)**2)', 'robust = 1 / (1 + (standardized / 2.4)**2)').replace('iteration in (3, 6, 9, 13, 16)', 'iteration in (3, 6, 10, 15, 19)')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v4.py
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text().replace('gaussian_filter1d(covariance, 2.', 'gaussian_filter1d(covariance, 1.25').replace('0.83 * narrow + 0.14 * broad + 0.03 * average','0.90 * narrow + 0.09 * broad + 0.01 * average')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v5.py
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text()
i=s.index('\ndef _joint_update')
s=s[:i]+'''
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

'''+s[i:]
s=s.replace('return delta, nuisance_rhs - nuisance_step(forward(delta))', 'return delta, nuisance_rhs - nuisance_step(forward(delta)), nuisance_inverse')
s=s.replace('delta, nuisance_delta = _joint_update(', 'delta, nuisance_delta, nuisance_inverse = _joint_update(')
s=s.replace('''        electronics[:, :knots] = electronics[:, :knots].clip(0.48, 1.57)

    x =''','''        electronics[:, :knots] = electronics[:, :knots].clip(0.48, 1.57)
        if iteration == 10:
            precision, center = _adapt_gain_prior(
                electronics, nuisance_inverse, precision, center, knots
            )

    x =''')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v6.py
python3 - <<'PY'
from pathlib import Path
p=Path("alignment.py")
s=p.read_text()
idx=s.index('\ndef _spectral_precision')
s=s[:idx]+'''
def _studentized_residual(residual, sigma, modes, gain, previous_weights, precision):
    # Account for part of the sensor noise already fitted by the band-limited
    # reconstruction. The fit has more leverage where few contacts survive.
    data_precision = (gain**2 * previous_weights).T
    local = gaussian_filter1d(data_precision, 5., axis=0)
    gram = (modes.T[None, ...] * local[:, None, :]) @ modes
    covariance = 0.
    for group in np.array_split(precision, 6):
        covariance += len(group) * np.linalg.inv(gram + group.mean(axis=0))
    variance = np.sum((modes @ covariance) * modes, axis=2).T
    leverage = (2. / gain.shape[1]) * gain**2 * previous_weights * variance
    return residual / (sigma * np.sqrt(1. - leverage.clip(0., 0.65)))

'''+s[idx:]
s=s.replace('            else:\n                robust = _clean_probability(standardized, valid)', '''            else:
                standardized = _studentized_residual(
                    residual, sigma, modes, gain, weights * robust, spectral_precision
                )
                robust = _clean_probability(standardized, valid)''')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v7.py
python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text()
idx=s.index('\ndef _adapt_gain_prior')
s=s[:idx]+'''
def _rhythm_mean(coefficients, support):
    # Test whether sustained oscillations predict held-out intervals before
    # using them as a prior mean for a long cap-wide gap.
    length = support.size
    if np.convolve((support < 0.12).astype(int), np.ones(20), mode="valid").max() < 20:
        return np.zeros_like(coefficients)
    observed = support * (support > 0.45)
    if np.count_nonzero(observed) < length // 2:
        return np.zeros_like(coefficients)

    time = np.arange(length)
    train = observed * ((time // 64) % 4 != 1)
    test = observed - train
    if min(train.sum(), test.sum()) < 30:
        return np.zeros_like(coefficients)
    residual = _from_band(coefficients, length).T.copy()
    baseline = np.sum(test[:, None] * residual**2)
    estimate = np.zeros_like(residual)
    envelopes = np.maximum(0., 1. - np.abs(time[:, None] * (4. / length) - np.arange(5)))
    penalty = np.diff(np.eye(5), axis=0)
    precision = np.kron(np.eye(2), 5. * penalty.T @ penalty) + 0.2 * np.eye(10)
    grid = np.fft.rfftfreq(8 * length)
    candidates = (grid >= 7.5 / 256) & (grid <= 32. / 256)
    for _ in range(16):
        power = np.sum(np.abs(np.fft.rfft(train[:, None] * residual, n=8 * length, axis=0))**2, axis=1)
        bin_index = np.argmax(power * candidates)
        angle = 2 * np.pi * grid[bin_index] * time
        design = np.concatenate((envelopes * np.cos(angle)[:, None],
                                 envelopes * np.sin(angle)[:, None]), axis=1)
        transpose = design.T * train
        fit = design @ np.linalg.solve(transpose @ design + precision, transpose @ residual)
        improvement = np.sum(test[:, None] * fit * (2 * residual - fit))
        candidates &= np.abs(grid - grid[bin_index]) > 0.35 / 256
        if improvement < 0.008 * baseline:
            continue
        transpose = design.T * observed
        fit = design @ np.linalg.solve(transpose @ design + precision, transpose @ residual)
        estimate += fit
        residual -= fit
    return _to_band(estimate.T)

'''+s[idx:]
s=s.replace('spectral_precision):\n    channels, length', 'spectral_precision, spectral_mean):\n    channels, length')
s=s.replace('right -= spectral_precision @ coefficients','right -= spectral_precision @ (coefficients - spectral_mean)')
s=s.replace('    noise_floor =', '    spectral_mean = np.zeros_like(coefficients)\n    noise_floor =')
s=s.replace('        if iteration in (3, 6, 10, 15, 19):\n            spectral_precision = _spectral_precision(coefficients, noise_floor)', '''        if iteration == 15:
            support = (robust * valid).mean(axis=0)
            spectral_mean = _rhythm_mean(coefficients, support)
        if iteration in (3, 6, 10, 15, 19):
            spectral_precision = _spectral_precision(coefficients - spectral_mean, noise_floor)''')
s=s.replace('electronics, precision, center, coefficients, spectral_precision,','electronics, precision, center, coefficients, spectral_precision, spectral_mean,')
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v8.py
python3 - <<'PY'
from pathlib import Path
p=Path("alignment.py")
s=p.read_text()
a=s.index('def _initial_electronics')
b=s.index('\ndef _residual_scale',a)
s=s[:a]+'''def _initial_electronics(y, valid, design, sigma, precision, center):
    # Second differences retain the pilot while attenuating most scalp power.
    # Use only complete stencils, and retain raw samples to fit slow witnesses.
    diff_valid = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    diff_design = np.diff(design, n=2, axis=1)
    diff_y = np.diff(y, n=2, axis=1)
    coefficients = np.broadcast_to(center, (y.shape[0], center.size)).copy()
    knots = center.size // 3
    for _ in range(7):
        lhs = precision.copy()[None, ...]
        rhs = (precision @ center)[None, :, None]
        for observed, available, regressors, floor in (
            (y, valid, design, sigma),
            (diff_y, diff_valid, diff_design, np.sqrt(6.) * sigma),
        ):
            residual = observed - (regressors @ coefficients[..., None])[..., 0]
            scale = _residual_scale(residual, available, floor)
            weights = available / (scale**2 * np.maximum(1., np.abs(residual) / (1.8 * scale)))
            transpose = regressors.transpose(0, 2, 1) * weights[:, None, :]
            lhs = lhs + transpose @ regressors
            rhs = rhs + transpose @ observed[..., None]
        coefficients = np.linalg.solve(lhs, rhs)[..., 0]
        coefficients[:, :knots] = coefficients[:, :knots].clip(0.48, 1.57)
    return coefficients

'''+s[b:]
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v9.py
cp /tmp/alignment_v7.py alignment.py
python3 - <<'PY'
from pathlib import Path
p=Path("alignment.py")
s=p.read_text()
a=s.index('    def precondition(vector):')
b=s.index('    delta = delta.reshape',a)
s=s[:a]+'''    # The spectral term covers well-observed regions. A second term in
    # prior-whitened coordinates covers directions lost in local gaps.
    prior_values, prior_vectors = np.linalg.eigh(spectral_precision)
    prior_root = (prior_vectors / np.sqrt(prior_values[:, None, :])) @ prior_vectors.transpose(0, 2, 1)
    typical_covariance = (prior_root @ prior_root).mean(axis=0)
    values, vectors = np.linalg.eigh(typical_covariance)
    typical_root = (vectors * np.sqrt(values)) @ vectors.T
    scaled_modes = modes @ typical_root
    local = gaussian_filter1d((weights * gain**2).T, 4., axis=0)
    local_gram = (scaled_modes.T[None, ...] * local[:, None, :]) @ scaled_modes
    local_inverse = np.linalg.inv(np.eye(modes.shape[1]) + local_gram)

    def precondition(vector):
        vector = vector.reshape(shape)
        samples = _from_band(prior_root @ vector, length)
        correction = (local_inverse @ samples.T[..., None])[..., 0].T
        return (preconditioner @ vector + prior_root @ _to_band(correction)).ravel()

    system = LinearOperator((coefficients.size, coefficients.size), matvec=matvec, dtype=np.float64)
    inverse = LinearOperator(system.shape, matvec=precondition, dtype=np.float64)
    delta, _ = cg(system, right.ravel(), M=inverse, rtol=2e-6, maxiter=280)
'''+s[b:]
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v10.py
python3 - <<'PY'
from pathlib import Path
p=Path("alignment.py")
s=p.read_text()
s=s.replace('18. * (fraction - 0.10), 0., 8.', '24. * (fraction - 0.10), 0., 11.')
a=s.index('    prior = 0.90')
b=s.index('    return np.linalg.inv(prior)', a)
s=s[:a]+'''    target = 0.94 * broad + 0.06 * average
    # Shrink noisy local cross-spectra toward the broader spatial estimate,
    # with less shrinkage for strongly directional peaks.
    diagonal = np.diagonal(target, axis1=1, axis2=2) + noise_floor
    scaled = narrow / np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])
    width = narrow.shape[1]
    mean = np.trace(scaled, axis1=1, axis2=2) / width
    square = np.mean(scaled**2, axis=(1, 2))
    diversity = np.maximum(square - mean**2 / width, 1e-12)
    shrinkage = np.clip((square + mean**2) / (12 * diversity), 0.08, 0.65)
    shrinkage = shrinkage[:, None, None]
    prior = (1. - shrinkage) * narrow + shrinkage * target
    prior += noise_floor * np.eye(coefficients.shape[1])
'''+s[b:]
p.write_text(s)
PY

cp alignment.py /tmp/alignment_v11.py
python3 - <<'PY'
from pathlib import Path
p=Path("alignment.py")
s=p.read_text()
a=s.index('    # The spectral term covers')
b=s.index('    delta = delta.reshape',a)
s=s[:a]+'''    def precondition(vector):
        return (preconditioner @ vector.reshape(shape)).ravel()

    system = LinearOperator((coefficients.size, coefficients.size), matvec=matvec, dtype=np.float64)
    inverse = LinearOperator(system.shape, matvec=precondition, dtype=np.float64)
    delta, _ = cg(system, right.ravel(), M=inverse, rtol=2e-6, maxiter=360)
'''+s[b:]
a=s.index('def _initial_electronics')
b=s.index('\ndef _residual_scale',a)
new=Path('/tmp/alignment_v9.py').read_text()
s=s[:a]+new[new.index('def _initial_electronics'):new.index('\ndef _residual_scale')]+s[b:]
s=s.replace('_BAND = slice(16, 161)', '_BAND = slice(16, 161)\n_GAIN_MIN, _GAIN_MAX = 0.5, 1.55')
s=s.replace('.clip(0.48, 1.57)', '.clip(_GAIN_MIN, _GAIN_MAX)')
s=s.replace('''def _joint_update(y, modes, gain, residual, weights, design,
                  electronics, electronics_precision, center, coefficients,
                  spectral_precision):
    channels, length = y.shape
    shape = coefficients.shape
    weighted_design = (design * weights[..., None]).transpose(0, 2, 1).copy()
    nuisance_precision = weighted_design @ design + electronics_precision
    nuisance_inverse = np.linalg.inv(nuisance_precision)
    weighted_inverse = nuisance_inverse @ weighted_design
    nuisance_gradient = (electronics - center) @ electronics_precision''','''def _joint_update(modes, gain, residual, weights, design, electronics,
                  electronics_precision, center, coefficients, spectral_precision):
    length = residual.shape[1]
    shape = coefficients.shape
    knots = center.size // 3
    weighted_design = (design * weights[..., None]).transpose(0, 2, 1).copy()
    nuisance_gradient = (electronics - center) @ electronics_precision
    descent = (weighted_design @ residual[..., None])[..., 0] - nuisance_gradient
    gains = electronics[:, :knots]
    gain_descent = descent[:, :knots]
    fixed = np.zeros_like(electronics, dtype=bool)
    fixed[:, :knots] = ((gains <= _GAIN_MIN) & (gain_descent < 0)
                       | (gains >= _GAIN_MAX) & (gain_descent > 0))
    free = ~fixed
    weighted_design *= free[..., None]
    nuisance_precision = weighted_design @ design + electronics_precision
    nuisance_precision *= free[:, None, :] & free[:, :, None]
    nuisance_precision += fixed[..., None] * np.eye(center.size)
    nuisance_inverse = np.linalg.inv(nuisance_precision)
    weighted_inverse = nuisance_inverse @ weighted_design
    nuisance_gradient *= free''')
s=s.replace('    return delta, nuisance_rhs - nuisance_step(forward(delta)), nuisance_inverse', '    return delta, nuisance_rhs - nuisance_step(forward(delta)), nuisance_inverse')
s=s.replace('''    knots = basis.shape[0]
    design =''','''    knots = basis.shape[0]
    sigma = np.maximum(sigma, 1e-4)
    design =''')
s=s.replace('''    for iteration in range(23):''','''    # Move from a convex robust loss to stronger outlier rejection once
    # the pilot and the scalp field are close enough to separate bursts.
    robust = np.ones_like(y)
    for iteration in range(23):''')
s=s.replace('''            robust = 1 / np.maximum(1., np.abs(residual) / (np.maximum(2. * sigma, 0.85 * scale)))''','''            cutoff = np.maximum(2. * sigma, 0.85 * scale)
            robust = 1 / np.maximum(1., np.abs(residual) / cutoff)''')
s=s.replace('''                robust = 1 / (1 + (standardized / 2.4)**2)''','''                scale = np.minimum(2. * sigma, _residual_scale(residual, valid, sigma))
                robust = 1 / (1 + (residual / (2.4 * scale))**2)''')
s=s.replace('''            y, modes, gain, residual, weights * robust, jacobian,''','''            modes, gain, residual, weights * robust, jacobian,''')
s=s.replace('''    x *= min(1., 100. / max(100., np.max(np.abs(x))))''','''    peak = np.max(np.abs(x))
    if peak > 100.:
        # A uniform rescaling keeps both projections intact.
        x *= np.nextafter(100., 0.) / peak''')
p.write_text(s)
PY

python3 - <<'PY'
from pathlib import Path
p=Path('alignment.py')
s=p.read_text().replace('24. * (fraction - 0.10), 0., 11.', '18. * (fraction - 0.10), 0., 8.')
start=s.index('    target = 0.94')
end=s.index('    return np.linalg.inv(prior)', start)
s=s[:start]+'''    prior = 0.90 * narrow + 0.09 * broad + 0.01 * average
    prior += noise_floor * np.eye(coefficients.shape[1])
'''+s[end:]
s=s.replace('    covariance = 0.\n    for group', '    covariance = np.zeros_like(gram)\n    for group')
s=s.replace('    local = gaussian_filter1d(data_precision, 5., axis=0)', '    local = gaussian_filter1d(data_precision, 5., axis=0, mode="wrap")')
s=s.replace('        lhs = precision.copy()[None, ...]', '        lhs = precision[None, ...]')
s=s.replace('            weights = available / (scale**2 * np.maximum(1., np.abs(residual) / (1.8 * scale)))', '''            inflation = np.maximum(1., np.abs(residual) / (1.8 * scale))
            weights = available / (scale**2 * inflation)''')
s=s.replace('''    length = residual.shape[1]
    shape = coefficients.shape''','''    """Solve a Gauss–Newton step, eliminating the per-contact electronics."""
    length = residual.shape[1]
    shape = coefficients.shape''')
s=s.replace('''    fixed[:, :knots] = ((gains <= _GAIN_MIN) & (gain_descent < 0)
                       | (gains >= _GAIN_MAX) & (gain_descent > 0))''','''    hit_lower_bound = (gains <= _GAIN_MIN) & (gain_descent < 0)
    hit_upper_bound = (gains >= _GAIN_MAX) & (gain_descent > 0)
    fixed[:, :knots] = hit_lower_bound | hit_upper_bound''')
s=s.replace('''    def matvec(vector):
        vector = vector.reshape(shape)''','''    # Apply the Schur complement through FFTs and small per-contact solves.
    def matvec(vector):
        vector = vector.reshape(shape)''')
s=s.replace('''        else:
            standardized = residual / sigma
            if iteration < 9:
                scale = np.minimum(2. * sigma, _residual_scale(residual, valid, sigma))
                robust = 1 / (1 + (residual / (2.4 * scale))**2)
            else:
                standardized = _studentized_residual(
                    residual, sigma, modes, gain, weights * robust, spectral_precision
                )
                robust = _clean_probability(standardized, valid)''','''        elif iteration < 9:
            robust = 1 / (1 + (residual / (2.4 * sigma))**2)
        else:
            standardized = _studentized_residual(
                residual, sigma, modes, gain, weights * robust, spectral_precision
            )
            robust = _clean_probability(standardized, valid)''')
p.write_text(s)
p=Path('decoder.py')
s=p.read_text().replace('"""Single-trial monitor. Extend forward to export the telemetry in CONTRACT.md."""\nfrom blocks import Backbone\nimport torch', '"""Single-trial monitor with temporal and electrode telemetry."""\nimport torch\n\nfrom blocks import Backbone')
p.write_text(s)
PY

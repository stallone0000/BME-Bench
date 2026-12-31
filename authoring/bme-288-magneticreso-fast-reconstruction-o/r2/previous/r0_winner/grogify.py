"""One-time calibration entry point."""
import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from datasets import Calibration


def _scout_prior(scout):
    """Build a mean anatomy and spatial scales for uncertainty around it."""
    smooth = gaussian_filter(scout, .55)
    fine = smooth - gaussian_filter(smooth, .9)
    anatomy = smooth + .65 * fine
    envelope = gaussian_filter(np.abs(smooth), 1.0)
    typical = np.quantile(envelope, .85)
    envelope = np.hypot(envelope, .10 * typical)
    dy, dx = np.gradient(smooth)
    edge_power = gaussian_filter(np.abs(dx)**2 + np.abs(dy)**2, .85)
    detail_scale = np.sqrt((.14 * envelope)**2 + .32 * edge_power)
    return anatomy.ravel(), fine.ravel(), envelope.ravel(), detail_scale.ravel()


def _regularized_kernels(systems, sigma, n_coils):
    """Allocate a common noise budget across the independent local fits."""
    limit = (1.13 - 1e-8)**2
    sizes = np.array([len(item[0]) for item in systems])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    eigenvalues = np.concatenate([item[0] for item in systems]).clip(0)
    weights = np.repeat([item[3] for item in systems], sizes)
    energy = np.concatenate([np.sum(np.abs(item[2])**2, axis=1) for item in systems])
    local_limit = (4. - 1e-8)**2 * n_coils

    def gain_squared(ridge):
        modal_gain = energy / (eigenvalues + ridge * weights)**2
        norms = np.add.reduceat(modal_gain, starts)
        return np.minimum(norms, local_limit).mean() / n_coils

    floor = max(sigma**2, 1e-16)
    ridge = _ridge_for_limit(gain_squared, floor, limit)
    for value, vectors, rhs, weight in systems:
        value = value.clip(0)
        modal_energy = np.sum(np.abs(rhs)**2, axis=1)

        def norm_squared(penalty):
            return np.sum(modal_energy / (value + penalty)**2)

        penalty = _ridge_for_limit(norm_squared, ridge * weight, local_limit)
        coefficients = vectors @ (rhs / (value[:, None] + penalty))
        peak = np.max(np.abs(coefficients))
        yield coefficients * min(1., (5. - 1e-8) / max(peak, 1e-15))


def _ridge_for_limit(energy, lower, limit):
    if energy(lower) <= limit:
        return lower

    upper = 4 * lower
    while energy(upper) > limit:
        upper *= 4
    for _ in range(34):
        middle = (lower + upper) / 2
        if energy(middle) > limit:
            lower = middle
        else:
            upper = middle
    return upper


def calibrate(scan):
    with threadpool_limits(limits=1, user_api='blas'):
        return _calibrate(scan)


def _calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    n, n_shots, n_taps, _ = data.src_vecs.shape
    n_coils = data.img_cal.shape[0]
    anatomy, fine, envelope, detail_scale = _scout_prior(scan['scout'])

    # A few low-frequency modes describe contrast and phase uncertainty in
    # the scout. The spatially independent term retains support for fine detail.
    modes = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)
                      if x or y])
    mode_scale = np.exp(-.22 * np.sum(modes**2, axis=1))
    mode_scale *= .22 / np.linalg.norm(mode_scale)
    scout_features = np.column_stack([
        anatomy,
        .65 * fine,
        anatomy[:, None] * np.exp(2j * np.pi * (data.grd @ modes.T)) * mode_scale,
    ])

    spectral_frequency = np.fft.fftfreq(n)
    rad_sq = spectral_frequency[:, None]**2 + spectral_frequency[None, :]**2
    smooth_spectrum = np.exp(-2 * np.pi**2 * .95**2 * rad_sq)
    smooth_spectrum *= .16 / np.sqrt(np.mean(smooth_spectrum**2))
    smooth_spectrum = smooth_spectrum.reshape(n, n, 1)

    systems = []
    tap_indices = np.clip(np.arange(n)[:, None] + np.arange(n_taps) - n_taps//2,
                          0, n - 1)
    unique_taps = [np.unique(row, return_index=True)[1] for row in tap_indices]
    voxel_indices = np.arange(n*n)
    sigma = float(scan['sigma'])
    for i in range(n):
        taps = unique_taps[i]
        for shot in range(n_shots):
            source, target = data.pairs(shot, i, voxel_indices, field)
            source = source[:, taps, :].reshape(n*n, -1)
            responses = np.column_stack([source, target])
            g = scan['targets'][i, shot]
            carrier = np.exp(-2j * np.pi * (data.grd @ g))
            modulated = responses * carrier[:, None]
            scout = scout_features.T @ modulated
            colored = np.fft.fft2(
                (modulated * envelope[:, None]).reshape(n, n, -1),
                axes=(0, 1), norm='ortho') * smooth_spectrum
            independent = responses * detail_scale[:, None]
            features = np.concatenate([scout, colored.reshape(n*n, -1), independent]) / n

            # Fit complex responses directly: the resulting coefficients
            # multiply the measured data without a conjugation.
            inputs = features[:, :-n_coils]
            outputs = features[:, -n_coils:]
            covariance = inputs.conj().T @ inputs
            cross = inputs.conj().T @ outputs
            value, vectors = np.linalg.eigh(covariance)
            # Give outer k-space modest extra weight when allocating noise.
            wrapped = (g + n//2) % n - n//2
            weight = 1 / (1 + 1.5 * np.sum((wrapped / (n/2))**2))
            systems.append((value, vectors, vectors.conj().T @ cross, weight))

    bank = np.zeros((n, n_shots, n_coils, n_taps, n_coils), dtype=np.complex128)
    for index, coefficients in enumerate(_regularized_kernels(systems, sigma, n_coils)):
        i, shot = divmod(index, n_shots)
        taps = unique_taps[i]
        bank[i, shot][:, taps, :] = coefficients.T.reshape(n_coils, len(taps), n_coils)
    return field, bank

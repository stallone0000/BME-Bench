"""One-time calibration entry point."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from datasets import Calibration


def _channel_gains(scan):
    """Fit a shared magnetization per pilot site with mixture noise weights."""
    pilot = scan['pilot'].reshape(*scan['pilot'].shape[:2], -1)
    moving = scan['moving'][:, :, ::2, ::2].reshape(pilot.shape)
    present = abs(pilot) > 0
    gains = np.ones(pilot.shape[:2], dtype=complex)
    weights = present.astype(float)
    base_var, impulse_var = .029**2, .32**2 + .029**2
    for _ in range(24):
        response = gains[..., None]*moving
        magnetization = (np.sum(weights*response.conj()*pilot, axis=1)
                          / (np.sum(weights*abs(response)**2, axis=1)+1e-20))
        model = moving*magnetization[:, None, :]
        information = np.sum(weights*abs(model)**2, axis=2)
        updated = (np.sum(weights*model.conj()*pilot, axis=2)+1e-8) / (information+1e-8)
        log_gain = np.log(np.where(abs(updated) > .05, updated, 1))
        log_gain -= log_gain.mean(axis=1, keepdims=True)
        gains = np.exp(log_gain)
        squared = abs(pilot-gains[..., None]*model)**2
        odds = .065/.935 * base_var/impulse_var
        inlier = 1/(1+odds*np.exp(np.minimum(squared*(1/base_var-1/impulse_var), 60)))
        weights = present*(inlier+(1-inlier)*base_var/impulse_var)
    return gains


def _scout_prior(scout, xy):
    """Texture variance and coherent modes from the independent scout."""
    n = len(scout)
    frequencies_fft = np.fft.fftfreq(n)
    radius2 = frequencies_fft[:, None]**2 + frequencies_fft**2
    spectrum = np.fft.fft2(scout)
    # A bounded inverse of modest scout blur recovers coherent edge contrast.
    inverse_blur = np.minimum(np.exp(2*np.pi**2*.95**2*radius2), 3.5)
    taper = 1/(1+(radius2/.105)**4)
    coherent = np.fft.ifft2(spectrum*inverse_blur*taper)

    magnitude = abs(scout)
    noise = np.quantile(magnitude, .20)
    texture = gaussian_filter(np.maximum(magnitude**2-noise**2, 0), .65)
    edge_power = sum(abs(np.gradient(coherent, axis=axis))**2 for axis in (0, 1))
    texture = (.085*texture + .24*gaussian_filter(edge_power, .75)
               + .0001*np.max(texture) + 1e-9)
    y, x = np.mgrid[-3:4, -3:4]
    frequencies = np.column_stack((x.ravel(), y.ravel()))
    mode_strength = .055*np.exp(-np.sum(frequencies**2, axis=1)/4)
    mode_strength[len(mode_strength)//2] = 1.25
    modes = (coherent.ravel()[:, None]*np.exp(2j*np.pi*(xy @ frequencies.T))
             *np.sqrt(mode_strength))
    # Include uncertainty in the scout resolution and smooth contrast.
    contrast = gaussian_filter(coherent - scout, .55)
    blur_modes = contrast.ravel()[:, None] * np.exp(
        2j*np.pi*(xy @ frequencies[np.sum(frequencies**2, axis=1) <= 2].T))
    return texture.ravel(), np.column_stack((modes, .31*blur_modes))


def _kernel_systems(data, field, gains):
    scan = data.scan
    n, shots, taps, _ = data.src_vecs.shape
    coils = len(data.img_cal)
    cov_factor = np.linalg.cholesky(scan['cov'])
    white = solve_triangular(cov_factor, np.eye(coils), lower=True)
    texture, modes = _scout_prior(scan['scout'], data.grd)
    texture = np.sqrt(texture) / n
    modes /= n
    moving = scan['moving'].reshape(shots, coils, -1)
    reference = data.img_cal
    cartesian_phase = np.exp(-2j*np.pi * (scan['targets'] @ data.grd.T))
    source_locations = scan['targets'].astype(float) + data.src_vecs[:, :, taps//2]
    acquired_phase = np.exp(-2j*np.pi * (source_locations @ data.grd.T))
    freq = np.fft.fftfreq(n)
    radius2 = freq[:, None]**2 + freq**2
    texture_spectrum = np.sqrt(.32+.68*np.exp(-4*np.pi**2*.87**2*radius2))

    def texture_features(encoding):
        weighted = (encoding*texture).reshape(n, coils, n, n)
        features = np.fft.fft2(weighted, axes=(-2, -1), norm='ortho')
        return (features*texture_spectrum).reshape(n, coils, n*n)

    systems = []
    tap_offsets = np.arange(taps)-taps//2
    for shot in range(shots):
        physical = moving[shot]*gains[shot, :, None]
        encoded = (white @ physical)*np.exp(2j*np.pi*scan['te']*field[shot].ravel())
        actual_encoding = acquired_phase[:, shot, None, :]*encoded
        target_encoding = cartesian_phase[:, shot, None, :]*reference
        source_modes = (actual_encoding.reshape(-1, n*n) @ modes).reshape(n, coils, -1)
        target_modes = (target_encoding.reshape(-1, n*n) @ modes).reshape(n, coils, -1)
        source_features = texture_features(actual_encoding)
        target_features = texture_features(target_encoding)
        for i in range(n):
            locations = np.clip(i+tap_offsets, 0, n-1)
            # Repeated edge taps share one noise realization.
            unique = np.r_[0, np.flatnonzero(np.diff(locations))+1]
            ids = locations[unique]
            spatial = source_features[ids].reshape(-1, n*n)
            target = target_features[i]
            a = source_modes[ids].reshape(len(spatial), -1)
            b = target_modes[i]
            gram = spatial @ spatial.conj().T + a @ a.conj().T
            cross = target @ spatial.conj().T + b @ a.conj().T
            eigenvalues, vectors = np.linalg.eigh(gram)
            projected = cross @ vectors
            powers = np.sum(abs(projected)**2, axis=0)/coils
            systems.append((i, shot, unique, vectors, projected, powers,
                            np.maximum(eigenvalues, 0)))
    return white, systems


def _fit_bank(data, field, gains):
    scan = data.scan
    n, shots, taps, _ = data.src_vecs.shape
    coils = len(data.img_cal)
    white, systems = _kernel_systems(data, field, gains)
    base_reg = max(float(scan['sigma'])**2, 1e-12)
    reg = base_reg
    # A shared noise price lets well-conditioned samples carry more detail.
    cov = scan['cov']
    coupling = np.linalg.norm(cov-np.eye(coils))/np.sqrt(coils)
    budget = .735 - .175*np.clip((coupling-.68)/.85, 0, 1)
    kweight = 1 + 2.2*np.sum(np.sin(np.pi*scan['targets']/n)**2, axis=-1)
    def variance(price):
        return np.mean([np.sum(power/(eig+base_reg+(price-base_reg)/kweight[i, shot])**2)
                        for i, shot, _, _, _, power, eig in systems])
    if variance(reg) > budget**2:
        low, high = reg, reg*2
        while variance(high) > budget**2:
            low, high = high, high*2
        for _ in range(21):
            middle = (low+high)/2
            if variance(middle) > budget**2:
                low = middle
            else:
                high = middle
        reg = high
    bank = np.zeros((n, shots, coils, taps, coils), dtype=complex)
    for i, shot, unique, vectors, projected, _, eigenvalues in systems:
        denominator = eigenvalues + base_reg + (reg-base_reg)/kweight[i, shot]
        whitened = (projected/denominator) @ vectors.conj().T
        operator = whitened.reshape(coils, -1, coils) @ white
        row_scale = np.maximum(1, np.max(abs(operator), axis=(1, 2))/4.999999)
        noise_gain = np.linalg.norm(whitened/row_scale[:, None])/np.sqrt(coils)
        scale = row_scale * max(1, noise_gain/3.999999)
        bank[i, shot][:, unique, :] = operator/scale[:, None, None]
    return bank


def calibrate(scan):
    data = Calibration(scan)
    with threadpool_limits(limits=1):
        field = data.estimate()
        bank = _fit_bank(data, field, _channel_gains(scan))
    return field, bank

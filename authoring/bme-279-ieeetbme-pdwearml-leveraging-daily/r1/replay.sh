cat > utils_watch.py <<'PY'
"""Time-frequency analysis of one processed wrist recording."""

import numpy as np
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.ndimage import maximum_filter, maximum_filter1d


def _spectrum(signal, fs):
    """Complex, amplitude-scaled spectra at regularly spaced sample times."""
    hop = max(1, round(0.075 * fs))
    centers = np.arange(0, len(signal), hop)
    radius = round(1.0 * fs)
    offsets = np.arange(-radius, radius + 1)
    taper = np.exp(-0.5 * (offsets / (0.27 * fs)) ** 2)
    indices = centers[:, None] + offsets
    valid = (indices >= 0) & (indices < len(signal))
    weights = valid * taper
    frames = signal[indices.clip(0, len(signal) - 1)] * weights[..., None]
    fft_size = next_fast_len(8 * fs, real=True)
    freqs = rfftfreq(fft_size, 1 / fs)
    stop = np.searchsorted(freqs, 17.0, side="right")
    spectrum = rfft(frames, fft_size, axis=1)[:, :stop]
    spectrum *= (2 / weights.sum(axis=1))[:, None, None]
    return centers, freqs[:stop], spectrum


def _peak_power(power, bins_per_hz):
    """Give narrow, locally prominent spectral peaks most of the weight."""
    offset = round(0.875 * bins_per_hz)
    left = np.roll(power, offset, axis=1)
    right = np.roll(power, -offset, axis=1)
    contrast = np.maximum(power - 0.65 * (left + right), 0)
    contrast[:, :offset] = 0
    contrast[:, -offset:] = 0
    return contrast


def _vibration_axis(freqs, spectrum, power, prominence):
    """Estimate a fixed spatial direction from fundamental/overtone pairs."""
    bins_per_hz = 1 / freqs[1]
    bins = np.flatnonzero((freqs >= 2.9) & (freqs <= 8.0))
    nearby = np.arange(-3, 4)
    harmonic_bins = 2 * bins[:, None] + nearby
    overtone_peak = maximum_filter1d(prominence, size=5, axis=1)
    overtone = overtone_peak[:, harmonic_bins]
    choice = overtone.argmax(axis=-1)
    harmonic_index = harmonic_bins[np.arange(len(bins))[None, :], choice]
    upper = np.take_along_axis(spectrum, harmonic_index[..., None], axis=1)
    lower = spectrum[:, bins]
    upper_power = np.sum(abs(upper) ** 2, axis=-1)
    alignment = (
        abs(np.sum(lower.conj() * upper, axis=-1)) ** 2
        + abs(np.sum(lower * upper, axis=-1)) ** 2
    ) / (2 * power[:, bins] * upper_power + 1e-15)

    peak_width = max(3, round(0.625 * bins_per_hz))
    peaks = power == maximum_filter(power, size=(1, peak_width))
    harmonic_peaks = np.take_along_axis(prominence, harmonic_index, axis=1)
    strength = np.sqrt(prominence[:, bins] * harmonic_peaks)
    strength *= peaks[:, bins] * alignment**3
    strength *= np.clip((freqs[bins] * 2 - 5.8) / 2.2, 0.15, 1)
    weight = strength / (upper_power + 1e-12)
    covariance = np.einsum("tf,tfi,tfj->ij", weight, upper.real, upper.real)
    covariance += np.einsum("tf,tfi,tfj->ij", weight, upper.imag, upper.imag)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, -1]
    coherent_strength = strength.sum() * freqs[1]
    concentration = values[-1] / max(values.sum(), 1e-12)
    reference = np.sum(np.sqrt(prominence[:, bins]) * peaks[:, bins]) * freqs[1]

    # A weak or unresolved overtone supplies too little evidence for a hard null.
    confidence = np.clip((concentration - 0.49) / 0.31, 0, 1)
    confidence *= np.clip(coherent_strength / (0.055 * reference + 1e-12), 0, 1)

    # Strong, well aligned fundamental peaks refine the axis from the overtone.
    for _ in range(2):
        along = abs(lower @ axis) ** 2 / (power[:, bins] + 1e-12)
        weight = strength * along**5 / (power[:, bins] + 1e-12)
        refine = np.einsum("tf,tfi,tfj->ij", weight, lower.real, lower.real)
        refine += np.einsum("tf,tfi,tfj->ij", weight, lower.imag, lower.imag)
        _, vectors = np.linalg.eigh(covariance + 0.8 * refine)
        axis = vectors[:, -1]
    return axis, confidence


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    signal = np.column_stack((x, y, z))
    centers, freqs, spectrum = _spectrum(signal, frequency)
    power = np.sum(abs(spectrum) ** 2, axis=-1)
    prominence = _peak_power(power, 1 / freqs[1])
    vibration, confidence = _vibration_axis(freqs, spectrum, power, prominence)
    return dict(signal=signal, fs=frequency, centers=centers, freqs=freqs,
                spectrum=spectrum, vibration=vibration, confidence=confidence)
PY

cat > activity_combination_loader.py <<'PY'
"""Fuse independent activity recordings through shared tremor parameters."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, sosfiltfilt


def _directions(count):
    """An approximately uniform grid of unoriented unit axes."""
    z = (np.arange(count) + 0.5) / count
    azimuth = np.arange(count) * (np.pi * (3 - np.sqrt(5)))
    radius = np.sqrt(1 - z * z)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


def _project(record):
    axis = record["vibration"]
    rejection = record["confidence"]
    transform = np.eye(3) - rejection * np.outer(axis, axis)
    return record["spectrum"] @ transform, transform


def _axis_evidence(record, frequencies):
    spectrum, transform = _project(record)
    freqs = record["freqs"]
    band = (freqs >= 3.25) & (freqs <= 7.0)
    spectrum = spectrum[:, band]
    power = np.sum(abs(spectrum) ** 2, axis=-1)
    peak_weight = (power / (0.004 + power.max(axis=1, keepdims=True))) ** 1.3
    weight = peak_weight / (0.11 + np.sqrt(power)) ** 1.6
    kernel = np.exp(-0.5 * ((freqs[band] - frequencies[:, None]) / 0.53) ** 2)
    covariance = np.einsum("tf,tfi,tfj->fij", weight, spectrum.real, spectrum.real)
    covariance += np.einsum("tf,tfi,tfj->fij", weight, spectrum.imag, spectrum.imag)
    covariance = np.einsum("cf,fij->cij", kernel, covariance) / len(power)
    return covariance, transform


def _shared_parameters(records):
    frequencies = np.arange(4, 6.251, 0.125)
    evidence = [_axis_evidence(record, frequencies) for record in records]

    def scores(axes):
        score = np.zeros((len(axes), len(frequencies)))
        for covariance, transform in evidence:
            projected = axes @ transform
            length2 = np.sum(projected**2, axis=1)
            trace = np.trace(covariance, axis1=1, axis2=2)
            explained = np.einsum("ai,cij,aj->ac", projected, covariance, projected)
            explained /= np.maximum(length2[:, None], 0.0225)
            agreement = explained / (0.013 + trace)
            score += np.log(0.22 + agreement)
            score -= 0.035 * (1 - length2[:, None]) ** 3
        return score

    axes = _directions(600)
    axis_index, freq_index = np.unravel_index(np.argmax(scores(axes)),
                                             (len(axes), len(frequencies)))
    axis = axes[axis_index]
    for scale in (0.10, 0.03):
        nearby = np.vstack((axis, axis + scale * axes, axis - scale * axes))
        nearby /= np.linalg.norm(nearby, axis=1, keepdims=True)
        score = scores(nearby)
        axis_index, freq_index = np.unravel_index(np.argmax(score), score.shape)
        axis = nearby[axis_index]
    return axis, frequencies[freq_index]


def _ridge(power, freqs, nominal):
    """Track a continuous carrier, falling back to the shared rate in silence."""
    bins = np.flatnonzero((freqs >= max(3.25, nominal - 1.08)) &
                          (freqs <= min(7.0, nominal + 1.08)))
    amplitude = np.sqrt(power[:, bins])
    emission = 1.65 * np.log1p(amplitude / 0.065)
    emission -= 0.18 * ((freqs[bins] - nominal) / 0.65) ** 2
    change = (freqs[bins, None] - freqs[bins]) / 0.125
    transition = 0.26 * change**2
    back = np.empty(emission.shape, dtype=int)
    cost = emission[0]
    indexes = np.arange(len(bins))
    for frame in range(1, len(emission)):
        options = cost[:, None] - transition
        back[frame] = options.argmax(axis=0)
        cost = options[back[frame], indexes] + emission[frame]
    path = np.empty(len(emission), dtype=int)
    path[-1] = cost.argmax()
    for frame in range(len(path) - 1, 0, -1):
        path[frame - 1] = back[frame, path[frame]]
    return gaussian_filter1d(freqs[bins[path]], 2, mode="nearest")


def _smooth(values, seconds, fs):
    return gaussian_filter1d(values, seconds * fs, axis=0, mode="nearest")


def _vibration_overlap(record, ridge):
    """Measure evidence that a vibration ridge occupies the carrier band."""
    freqs = record["freqs"]
    bins = np.flatnonzero((freqs >= 2.9) & (freqs <= 8.0))
    along = abs(record["spectrum"] @ record["vibration"])
    upper = along[:, 2 * bins]
    fundamental = along[:, bins]
    paired = fundamental * upper
    peak = paired.max(axis=1)
    carrier_band = np.exp(-0.5 * ((freqs[bins] - ridge[:, None]) / 0.65)**2)
    coincidence = (paired * carrier_band).max(axis=1)
    return coincidence / (peak + 0.004)


def _recover(record, axis, nominal):
    fs = record["fs"]
    signal = record["signal"]
    freqs = record["freqs"]
    centers = record["centers"]
    vibration = record["vibration"]
    confidence = record["confidence"]
    spectrum, transform = _project(record)
    projected_axis = transform @ axis
    length = max(np.linalg.norm(projected_axis), 1e-8)
    beam = projected_axis / length
    matched = abs(spectrum @ beam) ** 2
    ridge = _ridge(matched, freqs, nominal)

    # Demodulate in the original time base, keeping the signed complex envelope.
    sample = np.arange(len(signal))
    rate = np.interp(sample, centers, ridge)
    phase = 2 * np.pi / fs * np.cumsum(rate)
    carrier = np.exp(1j * phase)
    lowpass = butter(3, 1.35, fs=fs, output="sos")
    envelope = sosfiltfilt(lowpass, 2 * signal * carrier.conj()[:, None],
                           axis=0, padtype="constant", padlen=min(len(signal) - 1, fs))
    projected = envelope @ transform
    main = projected @ beam

    # Estimate the local residual from sidebands and shrink weak envelopes.
    distance = abs(freqs[None, :] - ridge[:, None])
    sideband = (distance >= 1.35) & (distance <= 2.30) & (freqs >= 3.1)
    noise = np.ma.median(np.ma.array(np.sqrt(matched), mask=~sideband), axis=1)
    noise = median_filter(noise.filled(0), size=5, mode="nearest")
    noise = np.interp(sample, centers, noise)
    strength = np.sqrt(_smooth(abs(main)**2, 0.105, fs))
    threshold = 0.017 + 0.45 * np.minimum(noise, 0.23)
    gain = np.clip(1 - (threshold / (strength + 1e-8)) ** 2, 0, 1)

    # The perpendicular channels can reveal direction changes. Along the
    # rejected axis, infer the missing component from nearby separated periods.
    baseline = main[:, None] * (axis / max(length, 0.26))
    agreement = np.clip((strength / (2.4 * threshold + 1e-8)) - 0.25, 0, 1)
    delta = (projected - main[:, None] * beam) * agreement[:, None]
    if confidence > 0.05:
        delta -= (delta @ vibration)[:, None] * vibration
    delta_limit = 0.40 * abs(main) / max(length, 0.50)
    delta *= np.minimum(1, delta_limit / (np.linalg.norm(delta, axis=1) + 1e-8))[:, None]

    overlap = confidence * np.interp(sample, centers, _vibration_overlap(record, ridge))
    direct = envelope - baseline
    missing = direct @ vibration
    relative = np.real(missing * main.conj())
    weight = (1 - overlap)**4 * agreement
    prediction = _smooth(weight * relative, 0.54, fs)
    support = _smooth(weight * abs(main)**2, 0.54, fs)
    ratio = prediction / (support + 0.003)
    limit = 0.42 / max(length, 0.36)
    ratio = np.clip(ratio, -limit, limit)
    correction = ratio * main
    clean = (1 - overlap)**3
    clean *= np.clip(1.5 - abs(missing) / (limit * strength + 0.025), 0, 1)
    correction += clean * (missing - correction)
    estimate = baseline + delta + correction[:, None] * vibration
    estimate = gain[:, None] * np.real(estimate * carrier[:, None])
    return estimate


class ActivityCombLoader:
    def __init__(self, records):
        self.records = tuple(records)

    def merge_horizontal(self):
        axis, frequency = _shared_parameters(self.records)
        return self.records, axis, frequency

    def reconstruct(self, merged):
        records, axis, frequency = merged
        result = np.stack([_recover(record, axis, frequency) for record in records])
        norm = np.linalg.norm(result, axis=-1, keepdims=True)
        return result * np.minimum(1, 2 / np.maximum(norm, 1e-12))
PY

python3 - <<'PY'
p='utils_watch.py'
s=open(p).read().replace('from scipy.ndimage import maximum_filter, maximum_filter1d','from scipy.ndimage import gaussian_filter1d, maximum_filter\nfrom scipy.signal import butter, hilbert, sosfiltfilt, welch')
s=s.replace('    overtone_peak = maximum_filter1d(prominence, size=5, axis=1)\n    overtone = overtone_peak[:, harmonic_bins]','    overtone = prominence[:, harmonic_bins]')
pos=s.index('\ndef featureExtract')
s=s[:pos]+'''
def _remove_repetition(signal, fs):
    """Subtract harmonics that stay phase-locked with the slow motion."""
    freqs, psd = welch(signal, fs, axis=0, nperseg=min(len(signal), 8 * fs))
    slow = (freqs >= 0.20) & (freqs <= 1.65)
    if not slow.any():
        return signal
    motion_frequency = freqs[slow][psd[slow].sum(axis=1).argmax()]
    width = min(0.45, 0.58 * motion_frequency)
    motion_band = butter(3, [motion_frequency - width, motion_frequency + width],
                         btype="bandpass", fs=fs, output="sos")
    motion = sosfiltfilt(motion_band, signal, axis=0)
    _, vectors = np.linalg.eigh(motion.T @ motion)
    phase = np.unwrap(np.angle(hilbert(motion @ vectors[:, -1])))
    time = np.arange(len(signal)) / fs
    residual_phase = phase - 2 * np.pi * motion_frequency * time
    rate = gaussian_filter1d(np.gradient(residual_phase), 0.22 * fs)
    rate = np.clip(motion_frequency + rate * fs / (2 * np.pi),
                   0.50 * motion_frequency, 1.50 * motion_frequency)
    phase = 2 * np.pi / fs * np.cumsum(rate)
    corrected = signal.copy()
    envelope_filter = butter(3, 0.62, fs=fs, output="sos")
    for order in range(max(2, int(2.0 / motion_frequency)),
                       min(16, int(8 / motion_frequency) + 1)):
        carrier = np.exp(1j * order * phase)
        demodulated = sosfiltfilt(envelope_filter, 2 * signal * carrier.conj()[:, None],
                                 axis=0)
        # Trim intermittent interference while estimating the sustained motion.
        baseline = gaussian_filter1d(demodulated, 0.70 * fs, axis=0, mode="nearest")
        for _ in range(2):
            residual = np.linalg.norm(demodulated - baseline, axis=1)
            scale = max(0.035, np.median(residual))
            weight = 1 / (1 + (residual / (1.6 * scale)) ** 2)
            baseline = gaussian_filter1d(demodulated * weight[:, None], 0.52 * fs,
                                         axis=0, mode="nearest")
            baseline /= gaussian_filter1d(weight, 0.52 * fs, mode="nearest")[:, None]
        amplitude = np.linalg.norm(baseline, axis=1)
        middle = slice(min(fs, len(signal) // 4), -min(fs, len(signal) // 4))
        typical = np.median(amplitude[middle])
        level = np.percentile(amplitude[middle], 20)
        stability = abs(np.sum(baseline[middle], axis=0)).sum()
        stability /= np.linalg.norm(baseline[middle], axis=1).sum() + 1e-12
        confidence = np.clip((level - 0.026) / 0.058, 0, 1)
        confidence *= np.clip(2.6 * (stability - 0.12), 0, 1)
        capped = np.minimum(1, (2.2 * typical + 0.02) / (amplitude + 1e-8))
        corrected -= (confidence * capped)[:, None] * np.real(baseline * carrier[:, None])
    return corrected

''' + s[pos:]
s=s.replace('    centers, freqs, spectrum = _spectrum(signal, frequency)','''    signal = _remove_repetition(signal, frequency)
    # Reduce spectral leakage from the remaining tilt and low-order motion.
    highpass = butter(6, 2.7, btype="highpass", fs=frequency, output="sos")
    signal = sosfiltfilt(highpass, signal, axis=0, padlen=min(len(signal) - 1, frequency))
    centers, freqs, spectrum = _spectrum(signal, frequency)''')
open(p,'w').write(s)
PY

cp utils_watch.py ./wrist_old.py
python3 - <<'PY'
p='utils_watch.py'
s=open(p).read().replace('envelope_filter = butter(3, 0.62, fs=fs, output="sos")','envelope_filter = butter(3, min(0.38, 0.48 * motion_frequency), fs=fs, output="sos")')
s=s.replace('    for order in range(max(2, int(2.0 / motion_frequency)),\n                       min(16, int(8 / motion_frequency) + 1)):', '    for order in range(2, min(12, int(7 / motion_frequency) + 1)):')
s=s.replace('0.70 * fs', '0.95 * fs').replace('0.52 * fs', '0.87 * fs')
s=s.replace('np.percentile(amplitude[middle], 20)','np.percentile(amplitude[middle], 30)')
s=s.replace('confidence *= np.clip(2.6 * (stability - 0.12), 0, 1)','confidence *= np.clip(3.5 * (stability - 0.32), 0, 1)')
s=s.replace('(2.2 * typical + 0.02)', '(1.4 * level + 0.25 * typical)')
open(p,'w').write(s)
PY

python3 - <<'PY'
p='utils_watch.py';s=open(p).read()
a=s.index('    for order in range('); b=s.index('    return corrected',a)
s=s[:a]+'''    for order in range(max(2, int(2.25 / motion_frequency)),
                       min(14, int(7.5 / motion_frequency) + 1)):
        carrier = np.exp(1j * order * phase)
        demodulated = sosfiltfilt(envelope_filter, 2 * signal * carrier.conj()[:, None],
                                 axis=0)
        margin = min(fs, len(signal) // 4)
        middle = demodulated[margin:len(signal) - margin]
        baseline = np.median(middle.real, axis=0) + 1j * np.median(middle.imag, axis=0)
        amplitude = np.linalg.norm(baseline)
        consistency = amplitude / (np.median(np.linalg.norm(middle, axis=1)) + 1e-12)
        confidence = np.clip((consistency - 0.22) / 0.37, 0, 1)
        confidence *= np.clip((amplitude - 0.016) / 0.045, 0, 1)
        # Follow gradual changes in the strength of the phase-locked component.
        projection = np.real(demodulated @ baseline.conj()) / (amplitude**2 + 1e-12)
        modulation = gaussian_filter1d(np.clip(projection, 0.2, 2.2),
                                       0.75 * fs, mode="nearest")
        modulation = 0.40 + 0.60 * modulation
        corrected -= (confidence * modulation)[:, None] * np.real(carrier[:, None] * baseline)
''' +s[b:];open(p,'w').write(s)
PY

cp activity_combination_loader.py ./wrist_comb_old.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('    peak_weight = (power / (0.004 + power.max(axis=1, keepdims=True))) ** 1.3','''    background = np.quantile(power, 0.35, axis=0)
    excess = np.maximum(power - 1.4 * background, 0)
    peak_weight = (excess / (0.004 + power.max(axis=1, keepdims=True))) ** 1.3''')
s=s.replace('    lowpass = butter(3, 1.35, fs=fs, output="sos")','    lowpass = butter(4, 1.28, fs=fs, output="sos")')
s=s.replace('    threshold = 0.017 + 0.45 * np.minimum(noise, 0.23)\n    gain = np.clip(1 - (threshold / (strength + 1e-8)) ** 2, 0, 1)', '''    floor = np.quantile(strength, 0.28)
    threshold = 0.028 * length + 0.47 * np.minimum(noise, 0.23) + 0.75 * floor
    threshold = np.minimum(threshold, 0.32 * np.quantile(strength, 0.92) + 0.015)
    gain = np.clip(1 - (threshold / (strength + 1e-8)) ** 4, 0, 1)''')
s=s.replace('    delta = (projected - main[:, None] * beam) * agreement[:, None]', '''    off_axis = projected - main[:, None] * beam
    directional = _smooth(np.real(off_axis * main.conj()[:, None]), 0.16, fs)
    directional /= (_smooth(abs(main)**2, 0.16, fs) + 0.0015)[:, None]
    delta = directional * (main * agreement)[:, None]''')
open(p,'w').write(s)
PY

cp activity_combination_loader.py ./wrist_comb_prev.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('from scipy.signal import butter, sosfiltfilt','from scipy.signal import butter, freqz, sosfiltfilt\n\nfrom kernels import butter_bandpass')
a=s.index('    change = (freqs[bins, None]');b=s.index('\n\ndef _smooth',a)
s=s[:a]+'''    return _continuous_path(emission, freqs[bins], 0.26)


def _continuous_path(emission, frequencies, stiffness):
    change = (frequencies[:, None] - frequencies) / 0.125
    transition = stiffness * change**2
    back = np.empty(emission.shape, dtype=int)
    cost = emission[0]
    indexes = np.arange(len(frequencies))
    for frame in range(1, len(emission)):
        options = cost[:, None] - transition
        back[frame] = options.argmax(axis=0)
        cost = options[back[frame], indexes] + emission[frame]
    path = np.empty(len(emission), dtype=int)
    path[-1] = cost.argmax()
    for frame in range(len(path) - 1, 0, -1):
        path[frame - 1] = back[frame, path[frame]]
    return gaussian_filter1d(frequencies[path], 2, mode="nearest")
''' +s[b:]
a=s.index('\ndef _recover')
s=s[:a]+'''
def _demodulate(signal, carrier, fs, width):
    lowpass = butter(4, width, fs=fs, output="sos")
    return sosfiltfilt(lowpass, 2 * signal * carrier.conj(), axis=0,
                       padtype="constant", padlen=min(len(signal) - 1, fs))


def _vibration_model(record, initial_target, overlap):
    """Predict vibration along its axis from the measured overtone phase."""
    fs = record["fs"]
    along = record["signal"] @ record["vibration"]
    if record["confidence"] < 0.65:
        return np.zeros_like(along), 0.0

    freqs = record["freqs"]
    bins = np.flatnonzero((freqs >= 2.8) & (freqs <= 8.1))
    harmonic = abs(record["spectrum"] @ record["vibration"])
    evidence = np.log1p(harmonic[:, bins] / 0.13)
    evidence += 2.3 * np.log1p(harmonic[:, 2 * bins] / 0.055)
    ridge = _continuous_path(evidence, freqs[bins], 0.20)
    rate = np.interp(np.arange(len(along)), record["centers"], ridge)
    phase = 2 * np.pi / fs * np.cumsum(rate)
    overtone = _demodulate(along, np.exp(2j * phase), fs, 1.5)
    amplitude = abs(overtone)
    if np.median(amplitude) < 0.025:
        return np.zeros_like(along), 0.0

    b, a = butter_bandpass(0.3, 17, fs)
    _, fundamental_response = freqz(b, a, worN=rate, fs=fs)
    _, overtone_response = freqz(b, a, worN=2 * rate, fs=fs)
    phase += 0.5 * np.unwrap(np.angle(overtone / overtone_response))
    oscillator = np.exp(1j * phase) * fundamental_response
    template_amplitude = amplitude / np.maximum(abs(overtone_response), 0.45)
    fundamental = _demodulate(along - initial_target, np.exp(1j * phase), fs, 1.2)
    fundamental /= fundamental_response
    weight = 1 / (0.1 + overlap) * np.clip(amplitude / 0.12, 0, 1)
    weight[:fs // 2] = 0
    weight[-fs // 2:] = 0
    for _ in range(3):
        coefficient = np.sum(weight * template_amplitude * fundamental)
        coefficient /= np.sum(weight * template_amplitude**2) + 1e-12
        residual = abs(fundamental - coefficient * template_amplitude)
        weight *= 1 / (1 + (residual / 0.27)**2)

    energy = np.sum(weight * abs(fundamental)**2) + 1e-12
    fit = 1 - np.sum(weight * residual**2) / energy
    strength = np.clip((fit - 0.66) / 0.25, 0, 1) * record["confidence"]
    model = np.real(coefficient * template_amplitude * oscillator)
    return model, strength

''' + s[a:]
s=s.replace('    lowpass = butter(4, 1.28, fs=fs, output="sos")\n    envelope = sosfiltfilt(lowpass, 2 * signal * carrier.conj()[:, None],\n                           axis=0, padtype="constant", padlen=min(len(signal) - 1, fs))','''    envelope = _demodulate(signal, carrier[:, None], fs, 1.40)''')
s=s.replace('    direct = envelope - baseline\n    missing = direct @ vibration','''    baseline_along = baseline @ vibration
    model, fit = _vibration_model(
        record, np.real(baseline_along * carrier) * gain, overlap
    )
    model_envelope = _demodulate(model, carrier, fs, 1.40)
    missing = envelope @ vibration - baseline_along - fit * model_envelope
    overlap *= 1 - 0.65 * fit''')
open(p,'w').write(s)
PY

cp activity_combination_loader.py ./wrist_comb_model.py
cp ./wrist_comb_prev.py activity_combination_loader.py
cp utils_watch.py ./wrist_utils_before_refine.py
python3 - <<'PY'
p='utils_watch.py';s=open(p).read()
s=s.replace('def _remove_repetition(signal, fs):','def _remove_repetition(signal, fs, target=None):')
s=s.replace('    corrected = signal.copy()\n    envelope_filter', '''    corrected = signal.copy()
    if target is None:
        residual_signal = signal
    else:
        residual_signal = signal - target
        target_strength = np.sqrt(gaussian_filter1d(
            np.sum(target**2, axis=1), 0.23 * fs, mode="nearest"))
        quiet = 1 / (1 + (target_strength / 0.11)**4)
    envelope_filter''')
s=s.replace('2 * signal * carrier.conj()[:, None]', '2 * residual_signal * carrier.conj()[:, None]')
s=s.replace('        amplitude = np.linalg.norm(baseline)','''        if target is not None:
            local_weight = quiet[margin:len(signal) - margin]
            for _ in range(3):
                deviation = np.linalg.norm(middle - baseline, axis=1)
                scale = max(0.032, np.median(deviation))
                weight = local_weight / (1 + (deviation / (1.6 * scale))**2)
                baseline = np.sum(weight[:, None] * middle, axis=0) / weight.sum()
        amplitude = np.linalg.norm(baseline)''')
a=s.index('\ndef featureExtract')
s=s[:a]+'''
def _clean_signal(signal, fs, target=None):
    corrected = _remove_repetition(signal, fs, target)
    # Reduce spectral leakage from the remaining tilt and low-order motion.
    highpass = butter(6, 2.7, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(highpass, corrected, axis=0, padlen=min(len(signal) - 1, fs))


def refine_record(record, target):
    signal = _clean_signal(record["original"], record["fs"], target)
    _, _, spectrum = _spectrum(signal, record["fs"])
    return dict(record, signal=signal, spectrum=spectrum)


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    original = np.column_stack((x, y, z))
    signal = _clean_signal(original, frequency)
    centers, freqs, spectrum = _spectrum(signal, frequency)
    power = np.sum(abs(spectrum) ** 2, axis=-1)
    prominence = _peak_power(power, 1 / freqs[1])
    vibration, confidence = _vibration_axis(freqs, spectrum, power, prominence)
    return dict(original=original, signal=signal, fs=frequency, centers=centers,
                freqs=freqs, spectrum=spectrum, vibration=vibration, confidence=confidence)
'''
open(p,'w').write(s)
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('from scipy.signal import butter, sosfiltfilt','from scipy.signal import butter, sosfiltfilt\n\nfrom utils_watch import refine_record')
s=s.replace('        result = np.stack([_recover(record, axis, frequency) for record in records])','''        initial = [_recover(record, axis, frequency) for record in records]
        refined = [refine_record(record, target) for record, target in zip(records, initial)]
        axis, frequency = _shared_parameters(refined)
        result = np.stack([_recover(record, axis, frequency) for record in refined])''')
open(p,'w').write(s)
PY

cp activity_combination_loader.py ./wrist_comb_refine.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
a=s.index('\ndef _recover')
s=s[:a]+'''
def _spatial_filter(spectrum, beam, vibration, confidence):
    """Fit off-axis interference from bins with strong transverse energy."""
    transverse = np.cross(vibration, beam)
    transverse /= max(np.linalg.norm(transverse), 1e-8)
    primary = spectrum @ beam
    secondary = spectrum @ transverse
    secondary_power = abs(secondary)**2
    weight = secondary_power / (0.0036 + secondary_power + 0.24 * abs(primary)**2)
    cross = np.sum(weight * np.real(primary * secondary.conj()), axis=0)
    side = np.sum(weight * secondary_power, axis=0)
    cross = gaussian_filter1d(cross, 2.4)
    side = gaussian_filter1d(side, 2.4)
    slope = np.clip(cross / (side + 0.20), -1.2, 1.2) * confidence
    return primary - slope * secondary, transverse, slope

''' +s[a:]
s=s.replace('    matched = abs(spectrum @ beam) ** 2','''    primary, transverse, slope = _spatial_filter(spectrum, beam, vibration, confidence)
    matched = abs(primary) ** 2''')
s=s.replace('    main = projected @ beam','''    main = projected @ beam
    local_slope = np.interp(rate, freqs, slope)
    main -= local_slope * (projected @ transverse)''')
s=s.replace('    off_axis = projected - main[:, None] * beam','    off_axis = projected - (projected @ beam)[:, None] * beam')
open(p,'w').write(s)
PY

cp activity_combination_loader.py ./wrist_comb_spatial.py
python3 - <<'PY'
from pathlib import Path
p=Path('activity_combination_loader.py');s=p.read_text()
old=Path('./wrist_comb_model.py').read_text()
s=s.replace('from scipy.signal import butter, sosfiltfilt','from scipy.signal import butter, freqz, sosfiltfilt\n\nfrom kernels import butter_bandpass')
a=s.index('    change = (freqs[bins, None]'); b=s.index('\n\ndef _smooth',a)
s=s[:a]+old[old.index('    return _continuous_path'):old.index('\n\ndef _smooth')]+s[b:]
a=s.index('\ndef _recover')
new=old[old.index('\ndef _demodulate'):old.index('\ndef _recover')]
new=new.replace('    evidence = np.log1p(harmonic[:, bins] / 0.13)\n    evidence += 2.3 * np.log1p(harmonic[:, 2 * bins] / 0.055)', '''    lower = harmonic[:, bins]
    upper = np.minimum(harmonic[:, 2 * bins], 0.47 * lower)
    evidence = np.log1p(lower * upper / 0.012) + 0.48 * np.log1p(lower / 0.16)''')
a1=new.index('    weight = 1 /');b1=new.index('    return model, strength',a1)
new=new[:a1]+'''    weight = np.clip(amplitude / 0.12, 0, 1) / (0.20 + overlap)
    support = _smooth(weight * template_amplitude**2, 0.66, fs)
    coefficient = _smooth(weight * template_amplitude * fundamental, 0.66, fs)
    coefficient /= support + 0.0002
    for _ in range(2):
        residual = abs(fundamental - coefficient * template_amplitude)
        robust = weight / (1 + (residual / 0.24)**2)
        support = _smooth(robust * template_amplitude**2, 0.62, fs)
        coefficient = _smooth(robust * template_amplitude * fundamental, 0.62, fs)
        coefficient /= support + 0.0002

    residual = abs(fundamental - coefficient * template_amplitude)
    energy = _smooth(weight * abs(fundamental)**2, 0.52, fs) + 1e-8
    fit = 1 - _smooth(weight * residual**2, 0.52, fs) / energy
    strength = np.clip((fit - 0.68) / 0.27, 0, 1) * record["confidence"]
    strength *= np.clip((amplitude - 0.035) / 0.07, 0, 1)
    model = np.real(coefficient * template_amplitude * oscillator)
''' +new[b1:]
s=s[:a]+new+s[a:]
a=s.index('    # Estimate the local residual')
s=s[:a]+'''    # A nearly parallel pair makes the spatial null noisy. Use the overtone
    # to estimate vibration independently when it predicts the fundamental.
    if length < 0.65:
        overlap = np.interp(sample, centers, _vibration_overlap(record, ridge))
        initial = np.real(main * carrier) * (axis @ vibration) / max(length, 0.28)
        model, fit = _vibration_model(record, initial, overlap)
        cleaned = _demodulate(signal @ vibration - model, carrier, fs, 1.28)
        along = axis @ vibration
        mix = (0.65 - length) / 0.65 * fit
        main = (1 - mix) * main + mix * cleaned * length / along

''' +s[a:]
p.write_text(s)
PY

python3 - <<'PY'
p='utils_watch.py';s=open(p).read()
s=s.replace('from scipy.signal import butter, hilbert, sosfiltfilt, welch','from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt, welch')
s=s.replace('    hop = max(1, round(0.075 * fs))','''    decimation = max(1, int(fs) // 50)
    if decimation > 1:
        # Only the spectral analysis is decimated. Its passband ends at 17 Hz.
        signal = resample_poly(signal, 1, decimation, axis=0)
        fs = fs / decimation
    hop = max(1, round(0.075 * fs))''')
s=s.replace('    spectrum = rfft(frames, fft_size, axis=1)[:, :stop]', '    spectrum = rfft(frames, fft_size, axis=1)[:, :stop].copy()')
s=s.replace('    return centers, freqs[:stop], spectrum', '    return centers * decimation, freqs[:stop], spectrum')
open(p,'w').write(s)
PY

sed -i 's/fs = fs \/ decimation/fs = int(fs) \/\/ decimation/' utils_watch.py

cp activity_combination_loader.py ./wrist_comb_loose_gate.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('0.105, fs','0.075, fs')
s=s.replace('0.028 * length + 0.47 * np.minimum(noise, 0.23) + 0.75 * floor','0.053 * length + 0.43 * np.minimum(noise, 0.23) + 0.95 * floor')
s=s.replace('0.32 * np.quantile(strength, 0.92) + 0.015','0.42 * np.quantile(strength, 0.92) + 0.018')
s=s.replace('(threshold / (strength + 1e-8)) ** 4','(threshold / (strength + 1e-8)) ** 6')
open(p,'w').write(s)
PY

cp activity_combination_loader.py ./wrist_comb_before_crest.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('from kernels import butter_bandpass\n\nfrom utils_watch', 'from kernels import butter_bandpass\nfrom utils_watch')
s=s.replace('    spectrum = spectrum[:, band]\n    power = np.sum(abs(spectrum) ** 2, axis=-1)','''    power = np.sum(abs(spectrum) ** 2, axis=-1)
    offset = round(0.75 / freqs[1])
    shoulders = np.roll(power, offset, axis=1) + np.roll(power, -offset, axis=1)
    contrast = np.clip(1.25 - 0.75 * shoulders / (power + 1e-8), 0.10, 1)
    power = power[:, band]
    spectrum = spectrum[:, band]''')
s=s.replace('    weight = peak_weight / (0.11 + np.sqrt(power)) ** 1.6','    weight = contrast[:, band] * peak_weight / (0.11 + np.sqrt(power)) ** 1.6')
s=s.replace('    lowpass = butter(4, 1.28, fs=fs, output="sos")\n    envelope = sosfiltfilt(lowpass, 2 * signal * carrier.conj()[:, None],\n                           axis=0, padtype="constant", padlen=min(len(signal) - 1, fs))','    envelope = _demodulate(signal, carrier[:, None], fs, 1.28)')
s=s.replace('    if length < 0.65:\n        overlap = np.interp(sample, centers, _vibration_overlap(record, ridge))','    overlap = np.interp(sample, centers, _vibration_overlap(record, ridge))\n    if length < 0.65:')
s=s.replace('    overlap = confidence * np.interp(sample, centers, _vibration_overlap(record, ridge))','    overlap *= confidence')
s=s.replace('2 / np.maximum(norm, 1e-12)', '(2 - 1e-12) / np.maximum(norm, 1e-12)')
open(p,'w').write(s)
PY

python3 - <<'PY'
p='utils_watch.py';s=open(p).read()
s=s.replace('from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt, welch','from scipy.signal import butter, fftconvolve, hilbert, resample_poly, sosfiltfilt, welch')
a=s.index('\ndef _spectrum')
s=s[:a]+'''
def smooth_time(values, sigma):
    """Gaussian smoothing with endpoint extension along the sample axis."""
    if sigma < 24:
        return gaussian_filter1d(values, sigma, axis=0, mode="nearest")
    radius = int(4 * sigma + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma)**2)
    kernel /= kernel.sum()
    trailing_axes = (1,) * (values.ndim - 1)
    padding = [(radius, radius)] + [(0, 0)] * len(trailing_axes)
    padded = np.pad(values, padding, mode="edge")
    return fftconvolve(padded, kernel.reshape((-1,) + trailing_axes),
                       mode="valid", axes=0)

''' +s[a:]
s=s.replace('np.sqrt(gaussian_filter1d(\n            np.sum(target**2, axis=1), 0.23 * fs, mode="nearest"))','np.sqrt(np.maximum(smooth_time(np.sum(target**2, axis=1), 0.23 * fs), 0))')
s=s.replace('gaussian_filter1d(np.clip(projection, 0.2, 2.2),\n                                       0.75 * fs, mode="nearest")', 'smooth_time(np.clip(projection, 0.2, 2.2), 0.75 * fs)')
open(p,'w').write(s)
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('from utils_watch import refine_record','from utils_watch import refine_record, smooth_time')
s=s.replace('return gaussian_filter1d(values, seconds * fs, axis=0, mode="nearest")','return smooth_time(values, seconds * fs)')
open(p,'w').write(s)
PY

python3 - <<'PY'
p='utils_watch.py';s=open(p).read()
s=s.replace('import numpy as np','from functools import lru_cache\n\nimport numpy as np',1)
s=s.replace('    motion_frequency = freqs[slow][psd[slow].sum(axis=1).argmax()]','''    slow_power = psd[slow].sum(axis=1)
    if slow_power.max() * freqs[1] < 0.0025:
        return signal
    motion_frequency = freqs[slow][slow_power.argmax()]''')
a=s.index('    for order in range(');b=s.index('        margin =',a)
s=s[:a]+'''    orders = np.arange(max(2, int(2.25 / motion_frequency)),
                       min(14, int(7.5 / motion_frequency) + 1))
    carriers = np.exp(1j * phase[:, None] * orders)
    demodulations = sosfiltfilt(
        envelope_filter, 2 * residual_signal[:, None, :] * carriers.conj()[..., None],
        axis=0,
    )
    for carrier, demodulated in zip(carriers.T, demodulations.transpose(1, 0, 2)):
''' +s[b:]
a=s.index('\ndef _clean_signal')
s=s[:a]+'''
@lru_cache(maxsize=2)
def _tilt_filter(fs):
    return butter(6, 2.7, btype="highpass", fs=fs, output="sos")

''' +s[a:]
s=s.replace('    highpass = butter(6, 2.7, btype="highpass", fs=fs, output="sos")','    highpass = _tilt_filter(fs)')
open(p,'w').write(s)
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('import numpy as np','from functools import lru_cache\n\nimport numpy as np',1)
s=s.replace('def _directions(count):','@lru_cache(maxsize=1)\ndef _directions(count):')
s=s.replace('def _demodulate(signal, carrier, fs, width):\n    lowpass = butter(4, width, fs=fs, output="sos")', '''@lru_cache(maxsize=6)
def _envelope_filter(fs, width):
    return butter(4, width, fs=fs, output="sos")


def _demodulate(signal, carrier, fs, width):
    lowpass = _envelope_filter(fs, width)''')
s=s.replace('0.053 * length + 0.43 * np.minimum(noise, 0.23) + 0.95 * floor','0.056 * length + 0.43 * np.minimum(noise, 0.23) + 1.05 * floor')
open(p,'w').write(s)
PY


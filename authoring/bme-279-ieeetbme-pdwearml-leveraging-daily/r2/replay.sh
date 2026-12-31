set -eu
cat > utils_watch.py <<'PY'
"""Per-record, phase-preserving analysis of the wrist channels."""

from functools import lru_cache

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from kernels import butter_bandpass


ANALYSIS_RATE = 50


def smooth(values, seconds):
    return gaussian_filter1d(values, seconds * ANALYSIS_RATE, axis=0,
                             mode="nearest")


@lru_cache(maxsize=2)
def _input_filter(fs):
    return butter_bandpass(0.3, 17, fs)


def _edge_weight(frequency, low, high, transition):
    rise = np.clip((frequency - low) / transition, 0, 1)
    fall = np.clip((high - frequency) / transition, 0, 1)
    return np.sin(np.pi / 2 * rise)**2 * np.sin(np.pi / 2 * fall)**2


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = frequency
    samples = np.column_stack((x, y, z))
    b, a = _input_filter(fs)

    # The bandpass numerator is b[0] * (1-z^-1)^3 * (1+z^-1)^3.
    # Invert the causal part with zero history. The remaining binomial
    # filter is removed only in the frequency bands used for analysis.
    undone = lfilter(a / b[0], [1.0], samples, axis=0)
    for _ in range(3):
        undone = undone.cumsum(axis=0)
    undone /= 8
    # A centered binomial filter needs one and a half samples of lookahead.
    # Extend the record for the Fourier analysis, away from its real edges.
    padding = fs
    extended = np.pad(undone, ((padding, padding), (0, 0)), mode="reflect")
    size = next_fast_len(len(extended))
    f = fftfreq(size, 1 / fs)
    spectrum = fft(extended, size, axis=0)
    stride = fs // ANALYSIS_RATE
    sample_indices = padding + np.arange(0, len(samples), stride)
    inverse = np.zeros(size, dtype=complex)
    valid = (f > 0) & (f < 24)
    inverse[valid] = (2 * np.exp(3j * np.pi * f[valid] / fs)
                      / np.cos(np.pi * f[valid] / fs)**3)

    def band(low, high, transition):
        weights = inverse * _edge_weight(f, low, high, transition)
        return ifft(spectrum * weights[:, None], axis=0)[sample_indices]

    return {
        "fs": fs,
        "size": len(samples),
        "fundamental": band(2.7, 8.65, 0.85),
        "harmonic": band(7.5, 15.9, 0.9),
        "impact": np.sqrt(smooth(np.sum(abs(band(14.5, 23, 1.6))**2,
                                        axis=1), 0.08)),
    }
PY
cat > activity_combination_loader.py <<'PY'
"""Joint wrist-axis estimation and sample-aligned tremor reconstruction."""

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter, resample_poly

from utils_watch import ANALYSIS_RATE, _input_filter, smooth


def _power(x):
    return (x.conj() * x).real


def _line(x, width):
    covariance = smooth((x[:, :, None] * x[:, None, :].conj()).real, width)
    values, vectors = np.linalg.eigh(covariance)
    line = vectors[:, :, -1]
    flips = np.sum(line[1:] * line[:-1], axis=1) < 0
    line[1:] *= np.where(np.cumsum(flips) % 2, -1, 1)[:, None]
    return line, values


def _wrist_axis(records):
    normals, weights = [], []
    for record in records:
        harmonic, spectrum = _line(record["harmonic"], 0.065)
        fundamental = record["fundamental"]
        normal = np.cross(harmonic, fundamental)
        energy = np.sum(_power(fundamental), axis=1)
        strength = spectrum[:, -1]
        weight = (strength / (strength + 0.025)
                  * strength / (strength + 3 * spectrum[:, -2] + 0.003)
                  / (0.22 + energy) / (1 + (record["impact"] / 0.20)**4))
        normals.append(normal)
        weights.append(weight)

    normal = np.concatenate(normals)
    weight = np.concatenate(weights)
    axis = np.linalg.eigh(np.einsum("ni,nj,n->ij", normal.real, normal.real, weight)
                          + np.einsum("ni,nj,n->ij", normal.imag, normal.imag, weight))[1][:, 0]
    for _ in range(3):
        projected = _power(normal @ axis)
        reliable = weight / np.sqrt(0.015 + projected)
        matrix = (np.einsum("ni,nj,n->ij", normal.real, normal.real, reliable)
                  + np.einsum("ni,nj,n->ij", normal.imag, normal.imag, reliable))
        axis = np.linalg.eigh(matrix)[1][:, 0]
    return axis


def _fit(gram, target, curvature, ridge, step=4):
    """Regularized least squares on a piecewise linear time grid."""
    n, rank = target.shape
    cell, remainder = np.divmod(np.arange(n), step)
    right = remainder / step
    left = 1 - right
    nodes = cell[-1] + 2
    rhs = np.empty((nodes, rank))
    system = np.zeros((2 * rank + 1, nodes * rank))
    for i in range(rank):
        rhs[:, i] = (np.bincount(cell, left * target[:, i], minlength=nodes)
                     + np.bincount(cell + 1, right * target[:, i], minlength=nodes))
        for j in range(rank):
            element = gram[:, i, j]
            if i >= j:
                system[i-j, j::rank] = (
                    np.bincount(cell, left**2 * element, minlength=nodes)
                    + np.bincount(cell + 1, right**2 * element, minlength=nodes))
            system[rank+i-j, j:-rank:rank] = np.bincount(
                cell, left * right * element, minlength=nodes-1)

        diagonal = system[0, i::rank]
        diagonal += ridge[i]
        diagonal[:-2] += curvature[i]
        diagonal[1:-1] += 4 * curvature[i]
        diagonal[2:] += curvature[i]
        system[rank, i:-2*rank:rank] -= 2 * curvature[i]
        system[rank, i+rank:-rank:rank] -= 2 * curvature[i]
        system[2*rank, i:-2*rank:rank] += curvature[i]

    coeff = solveh_banded(system, rhs.ravel(), lower=True,
                          check_finite=False).reshape(nodes, rank)
    return left[:, None] * coeff[cell] + right[:, None] * coeff[cell + 1]


def _contact(record, axis, correction=None):
    x = record["fundamental"]
    parallel = x @ axis
    perpendicular = x - parallel[:, None] * axis
    if correction is not None:
        perpendicular -= correction
    transverse, _ = _line(perpendicular, 0.055)
    pilot = np.sum(perpendicular * transverse, axis=1)

    # Use the fundamental as a local oscillator for the overtone. This
    # rejects unrelated high-frequency motion without assuming an overtone
    # phase offset, and keeps short periods with a weak overtone usable.
    phase_step = np.angle(pilot[1:] * pilot[:-1].conj())
    phase_step = smooth(np.clip(phase_step, 0.30, 1.07), 0.075)
    phase = np.r_[0, np.cumsum(phase_step)]
    oscillator = np.exp(2j * phase)
    harmonic = smooth(record["harmonic"] * oscillator.conj()[:, None], 0.078)
    harmonic_parallel = harmonic @ axis
    harmonic_pilot = np.sum(harmonic * transverse, axis=1)
    quality = 1 / (1 + (record["impact"] / 0.22)**4)
    return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, quality


def _ratio_fit(contact, carrier=None):
    parallel, _, pilot, hp, ha, quality = contact
    if carrier is None:
        gram = (3 * quality * _power(hp))[:, None, None]
        rhs = (3 * quality * (hp.conj() * ha).real)[:, None]
        ratio = _fit(gram, rhs, [0.4], [0.016])[:, 0].clip(-1.45, 1.45)
        return parallel - pilot * ratio

    design = np.column_stack((pilot, carrier, 1j * carrier))
    gram = (design.conj()[:, :, None] * design[:, None, :]).real
    gram *= quality[:, None, None]
    rhs = (design.conj() * parallel[:, None]).real * quality[:, None]
    gram[:, 0, 0] += 4 * quality * _power(hp)
    rhs[:, 0] += 4 * quality * (hp.conj() * ha).real
    fit = _fit(gram, rhs, [1.2, 18, 18], [0.025, 0.12, 0.12])
    return fit[:, 0].clip(-1.45, 1.45), carrier * (fit[:, 1] + 1j * fit[:, 2])


def _ridge(signal, quality, center=None):
    n = len(signal)
    time = np.arange(n) / ANALYSIS_RATE
    freq = np.arange(3.8, 6.91, 0.1)
    oscillators = np.exp(2j * np.pi * time[:, None] * freq)
    projection = smooth((signal * quality)[:, None] * oscillators.conj(), 0.24)
    energy = _power(projection)
    if center is None:
        return freq, np.sum(np.minimum(energy, 0.45), axis=0)

    grid = np.arange(0, n, 5)
    emission = np.log1p(energy[grid] / 0.015)
    emission -= 0.075 * ((freq - center) / 0.62)**4
    delta = freq[:, None] - freq
    cost = 16 * delta**2
    score = emission[0]
    predecessors = np.empty(emission.shape, dtype=int)
    for i in range(1, len(grid)):
        move = score[:, None] - cost
        predecessors[i] = np.argmax(move, axis=0)
        score = emission[i] + np.max(move, axis=0)
    path = np.empty(len(grid), dtype=int)
    path[-1] = np.argmax(score)
    for i in range(len(grid)-1, 0, -1):
        path[i-1] = predecessors[i, path[i]]
    frequency = smooth(np.interp(np.arange(n), grid, freq[path]), 0.10)
    return np.exp(2j * np.pi / ANALYSIS_RATE * np.cumsum(frequency))


def _transverse_tremor(record, axis, transverse, ratio, pilot, tremor, quality):
    """Recover weaker axis components in the frame of the tremor phase."""
    x = record["fundamental"]
    perp = x - (x @ axis)[:, None] * axis
    # Along the transverse contact line, only the quadrature to the
    # vibration is informative. Across it, both quadratures are available.
    direction = transverse + ratio[:, None] * axis
    normal = direction / np.linalg.norm(direction, axis=1)[:, None]
    projector = np.eye(3) - normal[:, :, None] * normal[:, None, :]
    residual = perp + (x @ axis - tremor)[:, None] * axis
    residual = np.einsum("nij,nj->ni", projector, residual)
    phase = tremor / np.maximum(abs(tremor), 0.045)
    weighted = quality * np.minimum(1, abs(tremor) / 0.20)
    gram = smooth(projector * (weighted * _power(phase))[:, None, None], 0.16)
    rhs = smooth(residual * (weighted * phase.conj())[:, None], 0.16)
    # Penalize correction along the characteristic axis. That component
    # was already estimated using the independent overtone measurements.
    gram += 0.20 * np.eye(3) + 3 * np.outer(axis, axis)
    estimate = phase[:, None] * np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    estimate -= (estimate @ axis)[:, None] * axis
    length = np.linalg.norm(estimate, axis=1)
    estimate *= np.minimum(1, 0.34 * abs(tremor) / np.maximum(length, 1e-12))[:, None]
    return estimate


def _recover(record, contact, axis, center):
    initial = _ratio_fit(contact)
    carrier = _ridge(initial, contact[-1], center)
    ratio, tremor = _ratio_fit(contact, carrier)
    # Refine the carrier on the residual after the joint fit.
    signal = contact[0] - ratio * contact[2]
    carrier = _ridge(signal, contact[-1], center)
    ratio, tremor = _ratio_fit(contact, carrier)
    correction = _transverse_tremor(record, axis, contact[1], ratio,
                                   contact[2], tremor, contact[-1])
    contact = _contact(record, axis, correction)
    ratio, tremor = _ratio_fit(contact, carrier)
    correction = _transverse_tremor(record, axis, contact[1], ratio,
                                   contact[2], tremor, contact[-1])
    amplitude = abs(tremor)
    support = smooth(amplitude, 0.20)
    threshold = 0.025 + 0.017 * (1 - smooth(contact[-1], 0.22))
    gain = amplitude**2 / (amplitude**2 + threshold**2)
    gain *= np.clip((support - 0.030) / 0.072, 0, 1)
    signal = ((tremor[:, None] * axis + correction).real * gain[:, None])

    fs = record["fs"]
    raw = resample_poly(signal, fs // ANALYSIS_RATE, 1, axis=0,
                        padtype="line")[:record["size"]]
    b, a = _input_filter(fs)
    result = lfilter(b, a, raw - raw.mean(axis=0), axis=0)
    length = np.linalg.norm(result, axis=1)
    return result * (2 / np.maximum(2, length))[:, None]


class ActivityCombLoader:
    def __init__(self, records):
        self.records = tuple(records)

    def merge_horizontal(self):
        return self.records, _wrist_axis(self.records)

    def reconstruct(self, merged):
        records, axis = merged
        contacts = [_contact(record, axis) for record in records]
        spectra = [_ridge(_ratio_fit(contact), contact[-1]) for contact in contacts]
        freq = spectra[0][0]
        power = np.sum([score / max(np.max(score), 0.1) for _, score in spectra], axis=0)
        eligible = (freq >= 4.35) & (freq <= 6.35)
        center = freq[eligible][np.argmax(power[eligible])]
        return np.stack([_recover(record, contact, axis, center)
                         for record, contact in zip(records, contacts)])
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v1.py
python3 - <<'PY'
p='activity_combination_loader.py'
s=open(p).read().replace('def _ratio_fit(contact, carrier=None):','def _ratio_fit(contact, carrier=None, prior=None):')
s=s.replace('fit = _fit(gram, rhs, [1.2, 18, 18], [0.025, 0.12, 0.12])','''if prior is not None:
        shrink = 0.045 / np.maximum(prior, 0.035)
        gram[:, 1, 1] += shrink
        gram[:, 2, 2] += shrink
    fit = _fit(gram, rhs, [2.0, 24, 24], [0.012, 0.025, 0.025])''')
s=s.replace('return fit[:, 0].clip(-1.45, 1.45), carrier * (fit[:, 1] + 1j * fit[:, 2])','return fit[:, 0].clip(-1.45, 1.45), carrier * (fit[:, 1] + 1j * fit[:, 2])')
s=s.replace('ratio, tremor = _ratio_fit(contact, carrier)\n    correction = _transverse_tremor(record, axis, contact[1], ratio,\n                                   contact[2], tremor, contact[-1])\n    amplitude', '''ratio, tremor = _ratio_fit(contact, carrier)
    for _ in range(3):
        prior = np.maximum(smooth(abs(tremor), 0.12) - 0.022, 0.0)
        ratio, tremor = _ratio_fit(contact, carrier, prior)
    correction = _transverse_tremor(record, axis, contact[1], ratio,
                                   contact[2], tremor, contact[-1])
    amplitude''')
s=s.replace('support - 0.030) / 0.072','support - 0.035) / 0.052')
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v2.py
python3 - <<'PY'
p='activity_combination_loader.py'
s=open(p).read()
s=s.replace('harmonic = smooth(record["harmonic"] * oscillator.conj()[:, None], 0.078)','harmonic = smooth(record["harmonic"] * oscillator.conj()[:, None], 0.09)')
s=s.replace('quality = 1 / (1 + (record["impact"] / 0.22)**4)\n    return', '''quality = 1 / (1 + (record["impact"] / 0.22)**4)
    relative = harmonic_pilot * oscillator * np.exp(-2j * np.angle(pilot))
    doubled = relative**2
    consistency = np.sum(quality * doubled)
    offset = 0.5 * np.angle(consistency)
    error = 0.25 * np.angle(doubled * np.exp(-2j * offset))
    visibility = _power(relative) / (_power(relative) + 0.016)
    agreement = abs(consistency) / max(np.sum(abs(doubled) * quality), 1e-12)
    pilot = pilot * np.exp(0.65j * visibility * agreement * error)
    return''')
s=s.replace('parallel, _, pilot, hp, ha, quality = contact','parallel, _, pilot, hp, ha, quality = contact')
s=s.replace('shrink = 0.045 / np.maximum(prior, 0.035)','shrink = 0.07 / (1 + (prior / 0.105)**5)')
s=s.replace('fit = _fit(gram, rhs, [2.0, 24, 24], [0.012, 0.025, 0.025])','fit = _fit(gram, rhs, [1.6, 14, 14], [0.014, 0.035, 0.035])')
s=s.replace('amplitude = abs(tremor)\n    support', '''amplitude = abs(tremor)
    visibility = np.clip((smooth(amplitude, 0.23) - 0.045) / 0.11, 0, 1)
    support''')
s=s.replace('support - 0.035) / 0.052','support - 0.052) / 0.073')
s=s.replace('gain *= np.clip','gain *= np.clip')
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v3.py
python3 - <<'PY'
p='utils_watch.py'
s=open(p).read().replace('from scipy.signal import lfilter','from scipy.signal import find_peaks, lfilter')
s=s.replace('samples = np.column_stack((x, y, z))','samples = np.column_stack((x, y, z, ACCW2))')
s=s.replace('    return {\n        "fs"', '''    fundamental = band(2.7, 8.65, 0.85)[:, :3]
    _remove_cycle_locked(fundamental, band(0.28, 2.15, 0.20))
    return {
        "fs"''')
s=s.replace('"fundamental": band(2.7, 8.65, 0.85),','"fundamental": fundamental,')
s=s.replace('"harmonic": band(7.5, 15.9, 0.9),','"harmonic": band(7.5, 15.9, 0.9)[:, :3],')
s=s.replace('abs(band(14.5, 23, 1.6))','abs(band(14.5, 23, 1.6)[:, :3])')
s += '''


def _remove_cycle_locked(fundamental, movement):
    """Remove harmonics with a reproducible phase relative to a slow cycle."""
    n = len(movement)
    if n < 8 * ANALYSIS_RATE:
        return
    time = np.arange(n) / ANALYSIS_RATE
    size = next_fast_len(4 * n)
    taper = np.hanning(n)
    spectrum = np.abs(fft(movement * taper[:, None], size, axis=0))**2
    spectrum = spectrum[:int(1.8 * size / ANALYSIS_RATE)]
    power = spectrum / np.maximum(spectrum.max(axis=0), 0.01)
    candidates = []
    for channel in range(movement.shape[1]):
        peaks, _ = find_peaks(power[:, channel], height=0.12,
                              distance=max(1, int(0.14 * size / ANALYSIS_RATE)))
        candidates.extend((power[k, channel], k, channel) for k in peaks
                          if 0.52 <= k * ANALYSIS_RATE / size <= 1.73)
    used = []
    for _, index, channel in sorted(candidates, reverse=True):
        freq = index * ANALYSIS_RATE / size
        if any(abs(freq - prior) < 0.10 for prior in used):
            continue
        used.append(freq)
        oscillator = np.exp(2j * np.pi * freq * time)
        envelope = smooth(movement[:, channel] * oscillator.conj(), 0.75)
        phase = oscillator * np.exp(1j * np.angle(envelope))
        valid = abs(envelope) > 0.27 * np.median(abs(envelope))
        for order in range(max(2, int(2.9 / freq)), min(9, int(8 / freq) + 1)):
            carrier = phase**order
            demod = fundamental * carrier.conj()[:, None]
            segments = np.array([np.mean(demod[i:i+75], axis=0)
                                 for i in range(0, n-74, 75)])
            template = (np.median(segments.real, axis=0)
                        + 1j * np.median(segments.imag, axis=0))
            reference = np.linalg.norm(template)
            consistency = np.real(segments @ template.conj())
            repeatable = np.mean(consistency > 0.35 * reference**2)
            if reference > 0.021 and repeatable >= 0.66:
                local = smooth(demod, 1.5)
                amplitude = np.clip(np.real(local @ template.conj())
                                    / reference**2, 0.25, 1.65)
                fundamental -= (carrier * amplitude * valid)[:, None] * template
        if len(used) == 5:
            break
'''
open(p,'w').write(s)
PY
cp utils_watch.py ../../r2/replay/wrist_motion.py
sed -i '/    _remove_cycle_locked(fundamental, band/d' utils_watch.py

cp activity_combination_loader.py ../../r2/replay/wrist_v4.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
i=s.index('    relative =')
j=s.index('    return parallel',i)
s=s[:i]+'''    relative = harmonic_pilot * oscillator * np.exp(-2j * np.angle(pilot))
    weight = quality * np.minimum(_power(pilot), 0.7)
    consensus = np.sum(weight * relative)
    squared_consensus = np.sum(weight * relative**2)
    offset = 0.5 * np.angle(squared_consensus)
    if (consensus * np.exp(-1j * offset)).real < 0:
        offset += np.pi
    error = 0.5 * np.angle(relative * np.exp(-1j * offset))
    visibility = _power(relative) / (_power(relative) + 0.012)
    agreement = abs(squared_consensus) / max(np.sum(_power(relative) * weight), 1e-12)
    adjustment = smooth(visibility * np.clip(error, -0.65, 0.65), 0.055)
    corrected_phase = np.exp(1j * (np.angle(pilot) + adjustment * min(1, agreement * 2)))
    amplitude = smooth((pilot * corrected_phase.conj()).real, 0.055)
    pilot = corrected_phase * amplitude
''' + s[j:]
s=s.replace('    visibility = np.clip((smooth(amplitude, 0.23) - 0.045) / 0.11, 0, 1)\n','')
s=s.replace('shrink = 0.07 / (1 + (prior / 0.105)**5)','shrink = 0.30 / (1 + (prior / 0.15)**6)')
s=s.replace('support - 0.052) / 0.073','support - 0.047) / 0.070')
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v5.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, quality','return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, harmonic, quality')
s=s.replace('parallel, _, pilot, hp, ha, quality = contact','parallel, _, pilot, hp, ha, _, quality = contact')
i=s.index('def _transverse_tremor(')
j=s.index('def _recover(',i)
s=s[:i]+'''def _vector_fit(record, contact, axis, carrier, initial):
    """Fit both oscillations in XYZ, coupling the vibration to its overtone."""
    _, transverse, pilot, _, _, harmonic, quality = contact
    identity = np.eye(3)
    polarized = np.outer(axis, axis)
    design = np.column_stack((pilot, carrier, 1j * carrier))
    covariance = (design.conj()[:, :, None] * design[:, None, :]).real
    n = len(pilot)
    gram = (covariance[:, :, None, :, None] * identity[None, None, :, None, :]
            * quality[:, None, None, None, None]).reshape(n, 9, 9)
    rhs = (design.conj()[:, :, None] * record["fundamental"][:, None, :]).real
    rhs = (rhs * quality[:, None, None]).reshape(n, 9)

    # The overtone's changing complex amplitude is free, while its line
    # constrains the fundamental vibration in the same time neighborhood.
    covariance = (harmonic[:, :, None] * harmonic[:, None, :].conj()).real
    energy = np.trace(covariance, axis1=1, axis2=2)
    gram[:, :3, :3] += (7 * quality[:, None, None]
                         * (energy[:, None, None] * identity - covariance))
    precision = (0.10 * quality * _power(pilot))[:, None]
    gram[:, :3, :3] += precision[:, :, None] * (identity - polarized)
    rhs[:, :3] += precision * transverse

    support = smooth(abs(initial), 0.20)
    shrink = 0.50 / (1 + (support / 0.18)**6)
    off_axis = 0.12 + 0.15 / (1 + (support / 0.34)**4)
    penalty = (shrink[:, None, None] * identity
               + off_axis[:, None, None] * (identity - polarized))
    gram[:, 3:6, 3:6] += penalty
    gram[:, 6:9, 6:9] += penalty
    coefficients = _fit(gram, rhs, [1.3]*3 + [15]*6, [0.014]*9)
    return carrier[:, None] * (coefficients[:, 3:6] + 1j * coefficients[:, 6:9])


''' +s[j:]
i=s.index('    correction =',s.index('def _recover'))
j=s.index('    fs = record',i)
s=s[:i]+'''    vector = _vector_fit(record, contact, axis, carrier, tremor)
    parallel = vector @ axis
    perpendicular = vector - parallel[:, None] * axis
    contact = _contact(record, axis, perpendicular)
    vector = _vector_fit(record, contact, axis, carrier, parallel)
    amplitude = abs(vector @ axis)
    support = smooth(amplitude, 0.20)
    threshold = 0.025 + 0.017 * (1 - smooth(contact[-1], 0.22))
    gain = amplitude**2 / (amplitude**2 + threshold**2)
    gain *= np.clip((support - 0.045) / 0.10, 0, 1)
    signal = vector.real * gain[:, None]

''' +s[j:]
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v6.py
cp ../../r2/replay/wrist_v5.py activity_combination_loader.py
sed -i 's/band(2.7, 8.65, 0.85)/band(3.6, 8.1, 0.63)/' utils_watch.py

cp activity_combination_loader.py ../../r2/replay/wrist_v7.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, quality','return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, harmonic, quality')
s=s.replace('parallel, _, pilot, hp, ha, quality = contact','parallel, _, pilot, hp, ha, _, quality = contact')
i=s.index('def _transverse_tremor(');j=s.index('def _recover(',i)
s=s[:i]+'''def _transverse_tremor(record, axis, contact, ratio, tremor):
    """Recover weaker axis components in the frame of the tremor phase."""
    parallel, transverse, pilot, hp, _, harmonic, quality = contact
    x = record["fundamental"]
    direction = transverse + ratio[:, None] * axis
    # Where the overtone is visible, it gives an independent estimate
    # of contact orientation in the plane perpendicular to the wrist axis.
    side = np.cross(axis, transverse)
    deflection = (np.sum(harmonic * side, axis=1) * hp.conj()).real
    direction += (deflection / (_power(hp) + 0.026))[:, None] * side
    normal = direction / np.linalg.norm(direction, axis=1)[:, None]
    normal_gram = normal[:, :, None] * normal[:, None, :]
    projector = np.eye(3) - normal_gram
    residual = x - tremor[:, None] * axis
    phase = tremor / np.maximum(abs(tremor), 0.065)
    weighted = quality * np.minimum(1, abs(tremor) / 0.23)
    gram = smooth(projector * (weighted * _power(phase))[:, None, None], 0.19)
    demod = residual * phase.conj()[:, None]
    residual = np.einsum("nij,nj->ni", projector, demod)
    rhs = smooth(residual * weighted[:, None], 0.19)
    gram += 0.075 * np.eye(3) + 6 * np.outer(axis, axis)
    estimate = phase[:, None] * np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    estimate -= (estimate @ axis)[:, None] * axis
    length = np.linalg.norm(estimate, axis=1)
    estimate *= np.minimum(1, 0.36 * abs(tremor) / np.maximum(length, 1e-12))[:, None]
    return estimate


''' +s[j:]
s=s.replace('_transverse_tremor(record, axis, contact[1], ratio,\n                                   contact[2], tremor, contact[-1])','_transverse_tremor(record, axis, contact, ratio, tremor)')
open(p,'w').write(s)
PY
cp utils_watch.py ../../r2/replay/wrist_u7.py
python3 - <<'PY'
p='utils_watch.py';s=open(p).read().replace('    return {\n','    _remove_cycle_locked(fundamental, band(0.28, 2.15, 0.20))\n    return {\n')
s=s.replace('reference > 0.021 and repeatable >= 0.66','reference > 0.055 and repeatable >= 0.79')
s=s.replace('fundamental -= (carrier * amplitude * valid)','fundamental -= (0.75 * carrier * amplitude * valid)')
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v8.py
cp utils_watch.py ../../r2/replay/wrist_u8.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('from scipy.ndimage import gaussian_filter1d','from scipy.ndimage import maximum_filter1d')
s=s.replace('4 * quality * _power(hp)','2.8 * quality * _power(hp)').replace('4 * quality * (hp.conj()','2.8 * quality * (hp.conj()')
s=s.replace('[1.6, 14, 14]','[2.7, 27, 27]')
s=s.replace('gain *= np.clip((support - 0.047) / 0.070, 0, 1)','''peak = maximum_filter1d(support, size=45, mode="nearest")
    gain *= np.clip((peak - 0.142) / 0.080, 0, 1)
    gain *= np.clip((support - 0.047) / 0.070, 0, 1)''')
s=s.replace('    amplitude = abs(tremor)\n    support', '''    baseband = smooth(tremor * carrier.conj(), 0.17)
    increments = np.angle(baseband[1:] * baseband[:-1].conj())
    increments *= np.minimum(1, np.abs(baseband[1:]) / 0.18)
    correction_phase = np.r_[0, np.cumsum(smooth(np.clip(increments, -0.075, 0.075), 0.18))]
    carrier *= np.exp(1j * correction_phase)
    ratio, updated = _ratio_fit(contact, carrier, smooth(abs(tremor), 0.18))
    tremor = 0.30 * tremor + 0.70 * updated
    correction = _transverse_tremor(record, axis, contact, ratio, tremor)
    amplitude = abs(tremor)
    support''')
s=s.replace('    correction = _transverse_tremor(record, axis, contact, ratio, tremor)\n    baseband','    baseband')
open(p,'w').write(s)
p='utils_watch.py';s=open(p).read().replace('band(3.6, 8.1, 0.63)','band(3.69, 8.1, 0.60)');open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v9.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('def _transverse_tremor(record, axis, contact, ratio, tremor):','def _transverse_tremor(record, axis, contact, ratio, tremor, refine=False):')
s=s.replace('    normal = direction', '''    if refine:
        _, _, _, hp, ha, _, _ = contact
        adjustment = ((ha * hp.conj()).real - ratio * _power(hp))
        direction += (adjustment / (_power(hp) + 0.055))[:, None] * axis
    normal = direction''')
s=s.replace('gram += 0.075 * np.eye(3) + 6 * np.outer(axis, axis)','gram += 0.085 * np.eye(3) + (0.30 if refine else 6) * np.outer(axis, axis)')
s=s.replace('    estimate -= (estimate @ axis)[:, None] * axis\n','    if not refine:\n        estimate -= (estimate @ axis)[:, None] * axis\n')
s=s.replace('    amplitude = abs(tremor)\n    support','    correction = _transverse_tremor(record, axis, contact, ratio, tremor, refine=True)\n    amplitude = abs(tremor)\n    support')
s=s.replace('    correction = _transverse_tremor(record, axis, contact, ratio, tremor)\n    correction =', '    correction =')
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v10.py
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read().replace('phase = tremor / np.maximum(abs(tremor), 0.065)','phase = tremor').replace('[:, None, None], 0.19)', '[:, None, None], 0.38)').replace('rhs = smooth(residual * weighted[:, None], 0.19)','rhs = smooth(residual * weighted[:, None], 0.38)').replace('gram += 0.085 * np.eye(3) + (0.30 if refine else 6) * np.outer(axis, axis)','gram += 0.020 * np.eye(3) + (0.10 if refine else 6) * np.outer(axis, axis)')
open(p,'w').write(s)
PY
cp activity_combination_loader.py ../../r2/replay/wrist_v11.py
python3 - <<'PY'
p='activity_combination_loader.py'
s=open(p).read()
s=s.replace('    harmonic = smooth(record["harmonic"] * oscillator.conj()[:, None], 0.09)\n    harmonic_parallel', '''    quality = 1 / (1 + (record["impact"] / 0.22)**4)
    harmonic = smooth(record["harmonic"] * (oscillator.conj() * quality)[:, None],
                      0.09) / np.maximum(smooth(quality, 0.09), 0.15)[:, None]
    harmonic_parallel''')
s=s.replace('    quality = 1 / (1 + (record["impact"] / 0.22)**4)\n    relative','    relative')
s=s.replace('    pilot = corrected_phase * amplitude\n    return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, harmonic, quality',
'''    pilot = corrected_phase * amplitude
    confidence = 1 - 0.65 * agreement * visibility * np.sin(error)**2
    return (parallel, transverse, pilot, harmonic_pilot * confidence,
            harmonic_parallel * confidence, harmonic * confidence[:, None], quality)''')
# Keep the overtone and its projected amplitudes on the same scale.
s=s.replace('    parallel, transverse, pilot, hp, _, harmonic, quality = contact','    _, transverse, _, hp, ha, harmonic, quality = contact')
s=s.replace('        _, _, _, hp, ha, _, _ = contact\n','')
s=s.replace('    phase = tremor\n    weighted','    weighted')
s=s.replace('_power(phase))[:, None, None], 0.38)','_power(tremor))[:, None, None], 0.38)')
s=s.replace('demod = residual * phase.conj()','demod = residual * tremor.conj()')
s=s.replace('estimate = phase[:, None]', 'estimate = tremor[:, None]')
s=s.replace('    ratio, tremor = _ratio_fit(contact, carrier)\n    # Refine','    ratio, _ = _ratio_fit(contact, carrier)\n    # Refine')
s=s.replace('    ratio, tremor = _ratio_fit(contact, carrier)\n    for _','    _, tremor = _ratio_fit(contact, carrier)\n    for _')
s=s.replace('        ratio, tremor = _ratio_fit(contact, carrier, prior)','        _, tremor = _ratio_fit(contact, carrier, prior)')
s=s.replace('    return result * (2 / np.maximum(2, length))[:, None]','''    limit = np.nextafter(2.0, 0.0) - 4 * np.finfo(float).eps
    return result * (limit / np.maximum(limit, length))[:, None]''')
open(p,'w').write(s)
p='utils_watch.py';s=open(p).read().replace('\n\n\ndef _remove_cycle_locked','\n\ndef _remove_cycle_locked')
s=s.replace('    fundamental = band', '''    # Magnitude contributes to cadence detection only. All source mixing
    # and reconstruction use the measured XYZ axes.
    fundamental = band''')
s=s.replace('    _remove_cycle_locked(fundamental, band(0.28, 2.15, 0.20))\n    return', '''    _remove_cycle_locked(fundamental, band(0.28, 2.15, 0.20))
    high_band = band(14.5, 23, 1.6)[:, :3]
    return''')
s=s.replace('np.sqrt(smooth(np.sum(abs(band(14.5, 23, 1.6)[:, :3])**2,\n                                        axis=1), 0.08))','np.sqrt(smooth(np.sum(abs(high_band)**2, axis=1), 0.08))')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('/ 0.22)**4','/ 0.17)**4')
s=s.replace('    harmonic = smooth(record["harmonic"] * (oscillator.conj() * quality)[:, None],\n                      0.09) / np.maximum(smooth(quality, 0.09), 0.15)[:, None]','''    demodulated = record["harmonic"] * (oscillator.conj() * quality)[:, None]
    harmonic = smooth(demodulated, 0.105)
    harmonic /= np.maximum(smooth(quality, 0.105), 0.15)[:, None]''')
s=s.replace('corrected_phase.conj()).real, 0.055)','corrected_phase.conj()).real, 0.075)')
s=s.replace('    correction_phase = np.r_[0, np.cumsum(smooth(np.clip(increments, -0.075, 0.075), 0.18))]','''    correction_step = smooth(np.clip(increments, -0.075, 0.075), 0.18)
    correction_phase = np.r_[0, np.cumsum(correction_step)]''')
s=s.replace('    limit = np.nextafter(2.0, 0.0) - 4 * np.finfo(float).eps','    limit = 2.0 - 1e-12')
s=s.replace('    for _ in range(3):\n        prior =', '''    # Reweight the fit by the locally supported tremor envelope. In quiet
    # intervals the fit can still follow the vibration with its contact ratio.
    for _ in range(3):
        prior =''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('def _wrist_axis(records):\n    normals','''def _wrist_axis(records):
    # A plane spanned by the measured fundamental and the contact line
    # contains the tremor line when both sources are present.
    normals''')
s=s.replace('    system = np.zeros((2 * rank + 1, nodes * rank))','''    # Store the lower band of the normal equations. Each observation
    # touches two adjacent knots and each curvature term touches three.
    system = np.zeros((2 * rank + 1, nodes * rank))''')
s=s.replace('def _ratio_fit(contact, carrier=None, prior=None):\n    parallel','''def _ratio_fit(contact, carrier=None, prior=None):
    # Share the real parallel-to-transverse contact ratio across both
    # bands, and allow a separate complex tremor envelope in the fundamental.
    parallel''')
s=s.replace('def _ridge(signal, quality, center=None):\n    n','''def _ridge(signal, quality, center=None):
    """Score the frequency grid or follow a smooth per-record ridge."""
    n''')
s=s.replace('    fs = record["fs"]\n    raw','''    # Resampling preserves time zero. Restore the forward filter including
    # its startup response after centering the recovered trace.
    fs = record["fs"]
    raw''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read()
s=s.replace('import numpy as np','from typing import NamedTuple\n\nimport numpy as np',1)
s=s.replace('\n\ndef _power', '''

class _Contact(NamedTuple):
    parallel: np.ndarray
    transverse: np.ndarray
    pilot: np.ndarray
    harmonic_pilot: np.ndarray
    harmonic_parallel: np.ndarray
    harmonic: np.ndarray
    quality: np.ndarray


def _power''',1)
s=s.replace('    return (parallel, transverse, pilot, harmonic_pilot * confidence,','    return _Contact(parallel, transverse, pilot, harmonic_pilot * confidence,')
s=s.replace('contact[-1]','contact.quality').replace('contact[0] - ratio * contact[2]','contact.parallel - ratio * contact.pilot')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='activity_combination_loader.py';s=open(p).read();s=s.replace('    quality = 1 / (1 + (record["impact"] / 0.17)**4)','''    impact = record["impact"]
    impact_scale = max(0.098, 1.6 * np.median(impact))
    quality = 1 / (1 + (impact / impact_scale)**4)''')
open(p,'w').write(s)
PY

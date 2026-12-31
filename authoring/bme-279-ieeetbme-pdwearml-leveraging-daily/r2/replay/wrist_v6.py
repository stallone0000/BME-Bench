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
    harmonic = smooth(record["harmonic"] * oscillator.conj()[:, None], 0.09)
    harmonic_parallel = harmonic @ axis
    harmonic_pilot = np.sum(harmonic * transverse, axis=1)
    quality = 1 / (1 + (record["impact"] / 0.22)**4)
    relative = harmonic_pilot * oscillator * np.exp(-2j * np.angle(pilot))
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
    return parallel, transverse, pilot, harmonic_pilot, harmonic_parallel, harmonic, quality


def _ratio_fit(contact, carrier=None, prior=None):
    parallel, _, pilot, hp, ha, _, quality = contact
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
    if prior is not None:
        shrink = 0.30 / (1 + (prior / 0.15)**6)
        gram[:, 1, 1] += shrink
        gram[:, 2, 2] += shrink
    fit = _fit(gram, rhs, [1.6, 14, 14], [0.014, 0.035, 0.035])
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


def _vector_fit(record, contact, axis, carrier, initial):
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


def _recover(record, contact, axis, center):
    initial = _ratio_fit(contact)
    carrier = _ridge(initial, contact[-1], center)
    ratio, tremor = _ratio_fit(contact, carrier)
    # Refine the carrier on the residual after the joint fit.
    signal = contact[0] - ratio * contact[2]
    carrier = _ridge(signal, contact[-1], center)
    ratio, tremor = _ratio_fit(contact, carrier)
    vector = _vector_fit(record, contact, axis, carrier, tremor)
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

"""Causal flat-panel calibration in detector pixel coordinates."""

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import convolve1d, distance_transform_edt, gaussian_filter, uniform_filter


_angles = np.arange(8) * (np.pi / 8)
_GAUGE_AXES = np.column_stack((np.cos(_angles), np.sin(_angles)))
_SCATTER_KERNEL = np.exp(-np.arange(-4, 5, dtype=np.float64) ** 2 / 8)
_SCATTER_KERNEL /= _SCATTER_KERNEL.sum()


def _leave_one_out(design):
    return np.stack([
        np.linalg.pinv(np.delete(design, i, axis=0)) for i in range(len(design))
    ])


_MONITOR_AXES = np.ones((7, 1))
_GAUGE_FITS = _leave_one_out(_GAUGE_AXES)
_MONITOR_FITS = _leave_one_out(_MONITOR_AXES)


def _instrument(readings, design, fits, sigma):
    """Marginalize over the identity of the contaminated channel."""
    readings = np.asarray(readings, dtype=np.float64)
    indices = np.arange(len(readings))
    keep = indices[:, None] != indices[None, :]
    candidates = (fits @ readings[np.nonzero(keep)[1]].reshape(len(readings), -1, 1))[..., 0]
    residual = (candidates @ design.T - readings) / sigma
    costs = np.sum(np.where(keep, residual ** 2, 0), axis=1)
    weights = np.exp(-0.5 * (costs - costs.min()))
    return (weights @ candidates) / weights.sum()


def _scatter_blur(image):
    return convolve1d(
        convolve1d(image, _SCATTER_KERNEL, axis=0, mode="mirror"),
        _SCATTER_KERNEL, axis=1, mode="mirror",
    )


def _invert_scatter(signal, scatter):
    # Whole-sample reflection diagonalizes the symmetric detector kernel
    # in the type-I cosine basis, including the first and last samples.
    eigenvalues = 1.0
    axes = []
    for axis, size in enumerate(signal.shape):
        if size > 1:
            angles = np.pi * np.arange(size) / (size - 1)
            eigenvalue = np.cos(angles[:, None] * np.arange(-4, 5)) @ _SCATTER_KERNEL
            eigenvalues = eigenvalues * (eigenvalue[:, None] if axis == 0 else eigenvalue)
            axes.append(axis)
    denominator = np.maximum(1 - scatter * eigenvalues, 1e-6)
    if not axes:
        return 1 + (signal - 1) / denominator
    coefficients = dctn(signal - 1, type=1, axes=axes)
    return 1 + idctn(coefficients / denominator, type=1, axes=axes)


def _fill(image, missing, fallback):
    """Interpolate across defects using the most locally consistent direction."""
    if not missing.any():
        return image
    if missing.all():
        return fallback.copy()
    v, u = np.nonzero(missing)
    height, width = image.shape
    value = np.zeros(len(v))
    weight = np.zeros(len(v))
    for dv, du in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sides = []
        for sign in (-1, 1):
            sample = np.zeros(len(v))
            distance = np.zeros(len(v))
            for radius in (1, 2, 3, 4):
                y, x = v + sign * dv * radius, u + sign * du * radius
                cy, cx = y.clip(0, height - 1), x.clip(0, width - 1)
                found = ((distance == 0) & (y == cy) & (x == cx) & ~missing[cy, cx])
                sample[found] = image[cy[found], cx[found]]
                distance[found] = radius
            sides.append((sample, distance))
        (a, left), (b, right) = sides
        span = (left + right).clip(1)
        confidence = ((left > 0) & (right > 0)) / (span * (0.015 + abs(a - b)) ** 2)
        value += confidence * (right * a + left * b) / span
        weight += confidence
    result = image.copy()
    found = weight > 0
    result[v[found], u[found]] = value[found] / weight[found]
    if not found.all():
        y, x = distance_transform_edt(missing, return_distances=False, return_indices=True)
        result[v[~found], u[~found]] = image[y[v[~found], u[~found]], x[v[~found], u[~found]]]
    return result


def _invert_spectrum(transmission, soft):
    transmission = np.clip(transmission, 1e-6, 1.0)
    optical_depth = -np.log(transmission)
    line = optical_depth / (0.79 + 0.52 * soft)
    if soft == 0 or soft == 1:
        return line
    for _ in range(5):
        fraction = soft * np.exp(-0.52 * line)
        mix = 1 - soft + fraction
        error = 0.79 * line - np.log(mix) - optical_depth
        line -= error / (0.79 + 0.52 * fraction / mix)
    return np.maximum(line, 0)


class PanelStream:
    def __init__(self, mix):
        """Start an independent scan with two initially empty lag reservoirs."""
        self._mix = np.array(mix, dtype=np.float64, copy=True).reshape(2, 1, 1)
        self._history = None
        self._noise = None

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        """Commit the calibrated line integrals and signed (u, v) shift for one view."""
        shift = _instrument(gauge, _GAUGE_AXES, _GAUGE_FITS, 0.22).clip(-16, 16)
        gain = max(_instrument(monitor, _MONITOR_AXES, _MONITOR_FITS, 0.003)[0], 1e-4)
        raw = np.asarray(projections, dtype=np.float64)
        missing = np.asarray(invalid, dtype=bool) | ~np.isfinite(raw)
        if self._history is None:
            self._history = np.zeros((2, *raw.shape))
        retention = np.asarray(retain, dtype=np.float64).reshape(2, 1, 1)
        carried = retention * self._history
        current_weight = 1 - np.sum(self._mix * retention)
        readout = np.exp(-np.where(missing, 0.0, raw).clip(-30, 30))
        signal = (readout - (self._mix * carried).sum(axis=0)) / current_weight / gain

        # Estimate fluctuation amplitude from mixed differences, which cancel
        # linear trends along both detector axes. The scale follows shot noise.
        if min(signal.shape) > 1:
            difference = np.diff(np.diff(signal, axis=0), axis=1)
            local = uniform_filter(np.maximum(signal, 0.025), size=2)[1:, 1:]
            valid = ~(missing[1:, 1:] | missing[:-1, 1:] | missing[1:, :-1] | missing[:-1, :-1])
            samples = np.abs(difference[valid]) / (2 * np.sqrt(local[valid]))
            if samples.size:
                estimate = np.quantile(samples, 0.4) / 0.5244
                if self._noise is None:
                    self._noise = estimate
                else:
                    self._noise = 0.65 * self._noise + 0.35 * estimate
        noise = float(np.clip(self._noise or 0.0, 0.0, 0.04))

        signal = _fill(signal, missing, np.ones_like(signal))
        transmission = _invert_scatter(signal, float(scatter)) if scatter else signal
        mono = _invert_spectrum(transmission, float(soft))

        if noise > 0.001:
            # Estimate the local log-domain noise after the spectral inversion.
            # Shrink fine detail where it is consistent with read/shot noise,
            # reducing the amount of smoothing near resolved edges.
            sigma_t = noise * np.sqrt(np.maximum(signal, 0.025))
            base_t = gaussian_filter(transmission, 1.25, mode="mirror")
            mono = _invert_spectrum(np.maximum(transmission, 0.23 * base_t), float(soft))
            slope = (1.31 * soft * np.exp(-1.31 * mono)
                     + 0.79 * (1 - soft) * np.exp(-0.79 * mono))
            slope_base = gaussian_filter(slope, 0.95, mode="mirror")
            sigma = sigma_t / np.maximum(slope_base, 0.012)
            mono = np.maximum(mono - 0.48 * sigma ** 2, 0)
            fine = gaussian_filter(mono, 0.72, mode="mirror")
            middle = gaussian_filter(mono, 1.40, mode="mirror")
            coarse = gaussian_filter(mono, 2.35, mode="mirror")
            fine_detail = mono - fine
            middle_detail = fine - middle
            coarse_detail = middle - coarse
            fine_energy = uniform_filter(fine_detail ** 2, size=3, mode="mirror")
            mid_energy = uniform_filter(middle_detail ** 2, size=5, mode="mirror")
            coarse_energy = uniform_filter(coarse_detail ** 2, size=5, mode="mirror")
            variance = sigma ** 2
            coarse_gain = np.clip(1 - 0.018 * variance / np.maximum(coarse_energy, 1e-12), 0, 1)
            mid_gain = np.clip(1 - 0.072 * variance / np.maximum(mid_energy, 1e-12), 0, 1)
            fine_gain = np.clip(1 - 0.67 * variance / np.maximum(fine_energy, 1e-12), 0, 1)
            mono = coarse + coarse_gain * coarse_detail + mid_gain * middle_detail
            mono = np.maximum(mono + fine_gain * fine_detail, 0)

        if missing.any():
            mono = _fill(mono, missing, np.zeros_like(mono))
        fitted = soft * np.exp(-1.31 * mono) + (1 - soft) * np.exp(-0.79 * mono)
        if scatter:
            fitted += float(scatter) * _scatter_blur(1 - fitted)
        # Keep a low-noise estimate of the physical pixel signal in the
        # reservoirs. Preserve data fidelity at valid pixels in clean scans.
        memory_input = np.where(missing | (noise > 0.001), fitted, signal) * gain
        self._history = carried + (1 - retention) * np.maximum(memory_input, 0)
        return mono.astype(np.float32), shift.astype(np.float32)

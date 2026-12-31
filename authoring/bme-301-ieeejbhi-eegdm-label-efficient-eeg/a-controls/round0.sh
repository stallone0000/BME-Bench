#!/bin/bash
set -eu
python3 - <<'PY'
p='model/classifier.py'
s=open(p).read(); s=s[:s.index('        raise NotImplementedError',s.index('    # Downstream extension'))]+'''        from .decoder import recover_leads

        voltages = recover_leads(tokens)
        return voltages
'''
open(p,'w').write(s)
PY
cat > model/decoder.py <<'PY'
import functools

import numpy as np
import torch


@functools.lru_cache(maxsize=1)
@torch.no_grad()
def _first_layer():
    from encoder import Encoder

    model = Encoder().extract.model
    block = model.layers[0]
    taps, _ = block.layer.kernel(L=1000)
    impulse = torch.zeros(8, 2048)
    impulse[:, :1000] = taps[0, :8]
    impulse[:, -1000:] = taps[1, :8].flip(-1)
    impulse[:, 0] += block.layer.D[0, :8]
    # Response to a whole pool held constant, averaged over the output pool.
    coarse = sum(
        impulse[:, (4 * torch.arange(512) + offset) % 2048] * (4 - abs(offset)) / 4
        for offset in range(-3, 4)
    )
    grid = torch.linspace(-1.24, 1.24, 2481).unsqueeze(-1)
    labels = torch.arange(8).reshape(-1, 1)
    condition = block.cond_linear(model.calc_cond(torch.ones_like(labels), labels))[0]
    table = block.pre_layer(block.prenorm1(model.in_layer(grid)) + condition)[:, :8]
    return table, torch.fft.rfft(coarse), torch.fft.rfft(impulse)


def recover_leads(tokens):
    """Invert the pooled gate measurements in the encoder's voltage coordinates."""
    if torch.get_num_threads() > 2:
        torch.set_num_threads(2)
    table, coarse_kernel, raw_kernel = _first_layer()
    voltage_shape = (len(tokens), 8, 1000)
    mean = torch.from_numpy(np.ascontiguousarray(tokens[:, 0, :, 0].transpose(0, 2, 3, 1)))
    mean = mean.reshape(-1, 8, 250)
    deviation = torch.from_numpy(np.ascontiguousarray(tokens[:, 0, :, 1].transpose(0, 2, 3, 1)))
    deviation = deviation.reshape_as(mean)
    # Scale the gate errors to account for the sigmoid's local sensitivity.
    scale = (mean * (1 - mean)).clamp_min(0.14).reciprocal()

    def filtered(values, kernel, length):
        lookup = (values * 1000 + 1240).clamp(0, 2479.999)
        index = lookup.long()
        activity = torch.lerp(table[index], table[index + 1], (lookup - index).unsqueeze(-1))
        activities = torch.fft.rfft(activity.transpose(-1, -2).contiguous(), n=length)
        return torch.fft.irfft(activities * kernel, n=length)[..., :values.shape[-1]]

    zero = torch.zeros((1, 250))
    slope = (table[1241] - table[1239]) * 500
    transfer = coarse_kernel * slope[:, None]
    inverse = transfer.conj() / (transfer.abs().square().sum(0) + 0.03)
    logit = torch.logit(mean.clamp(1e-5, 1 - 1e-5))
    residual = logit - filtered(zero, coarse_kernel, 512)
    pooled = torch.fft.irfft((torch.fft.rfft(residual, n=512) * inverse).sum(1), n=512)[..., :250]
    pooled = pooled.clamp(-1.15, 1.15).contiguous().requires_grad_()

    def optimize(values, objective, iterations):
        optimizer = torch.optim.LBFGS([values], max_iter=iterations, history_size=7,
                                      line_search_fn="strong_wolfe", tolerance_grad=1e-8)

        def closure():
            optimizer.zero_grad()
            loss = objective(values)
            loss.backward()
            return loss

        optimizer.step(closure)
        return values.detach()

    def coarse_error(values):
        error = filtered(values, coarse_kernel, 512) - logit
        return error.square().mean() + 0.001 * values.diff().square().mean()

    pooled = optimize(pooled, coarse_error, 15)
    from scipy.interpolate import CubicSpline

    initial = CubicSpline(np.arange(250) * 4 + 1.5, pooled.numpy(), axis=-1)(
        np.arange(1000)).astype(np.float32)
    raw = torch.from_numpy(initial).clamp(-1.16, 1.16).requires_grad_()

    def raw_error(values):
        gate = filtered(values, raw_kernel, 2048).sigmoid().unflatten(-1, (250, 4))
        gate_std, gate_mean = torch.std_mean(gate, dim=-1)
        mean_error = ((gate_mean - mean) * scale).square().mean()
        std_error = ((gate_std - deviation) * scale).square().mean()
        return mean_error + 0.45 * std_error + 0.002 * values.diff(n=2).square().mean()

    raw = optimize(raw, raw_error, 18).numpy().reshape(voltage_shape)
    magnitude = np.abs(raw)
    expanded = np.expm1(np.minimum(magnitude, np.log1p(255 * 2.4) / np.log(256))
                        * np.log(256)) / 255
    return (100 * np.copysign(np.where(magnitude > 1, expanded, magnitude), raw)).astype(np.float32)


def reconstruct(features, maps, prototype):
    """Return two source time series per epoch in microvolts."""
    return np.zeros((len(features), 2, 1000), dtype=np.float32)
PY
sed -i 's/torch.from_numpy(initial).clamp(-1.16, 1.16).requires_grad_()/torch.from_numpy(initial).clamp(-1.16, 1.16).contiguous().requires_grad_()/' model/decoder.py
python3 - <<'PY'
p='model/decoder.py'
s=open(p).read()
s=s[:s.index('\ndef reconstruct')]
open(p,'w').write(s)
PY
cat >> model/decoder.py <<'PY'


def _noise_precision(voltages, length):
    """Estimate a subject's spatial noise spectrum with robust Welch averaging."""
    from scipy.fft import rfft
    from scipy.ndimage import gaussian_filter1d

    window = np.hanning(128)
    frames = np.lib.stride_tricks.sliding_window_view(voltages, len(window), axis=-1)
    frames = frames[:, :, ::32].transpose(0, 2, 1, 3).reshape(-1, 8, len(window))
    spectra = rfft(frames * (window / np.linalg.norm(window)), axis=-1).transpose(2, 0, 1)
    power = np.abs(spectra) ** 2
    typical = np.median(power, axis=1)
    typical += np.maximum(typical.max(axis=1, keepdims=True) * 0.015, 0.015)
    energy = np.mean(power / typical[:, None, :], axis=-1)
    weights = np.minimum(1, 2.8 / np.maximum(energy, 1e-8)) ** 2
    covariance = np.einsum("fkl,fkm,fk->flm", spectra, spectra.conj(), weights)
    covariance /= weights.sum(axis=1)[:, None, None]
    covariance = gaussian_filter1d(covariance, 1.05, axis=0)
    diagonal = np.diagonal(covariance, axis1=1, axis2=2).real
    loading = 0.075 * diagonal + 0.035 * diagonal.mean(axis=1, keepdims=True) + 0.045
    covariance[:, np.arange(8), np.arange(8)] += loading

    position = np.arange(length // 2 + 1) * len(window) / length
    index = np.minimum(position.astype(int), len(window) // 2 - 1)
    weight = (position - index)[:, None, None]
    covariance = covariance[index] * (1 - weight) + covariance[index + 1] * weight
    hz = np.arange(length // 2 + 1) * 200 / length
    band = (hz ** 4 / (hz ** 4 + 1.45 ** 4)) / (1 + (hz / 52) ** 8)
    return np.linalg.inv(covariance) * band[:, None, None]


class _Morphology:
    """Positive and negative lobes with independently adjustable time scales."""

    def __init__(self, prototype):
        from scipy.interpolate import CubicSpline

        time = np.arange(-32, 69)
        taper = np.ones(101)
        taper[:6] = np.sin(np.linspace(0, np.pi / 2, 6)) ** 2
        taper[-11:] = np.cos(np.linspace(0, np.pi / 2, 11)) ** 2
        spike = np.minimum(prototype, 0) * taper
        slow = np.maximum(prototype, 0) * taper
        self.anchor = float(np.argmax(slow) - 32) if slow.max() else 25.
        self.spike = CubicSpline(time, spike, bc_type="clamped")
        self.slow = CubicSpline(time, slow, bc_type="clamped")

    @staticmethod
    def _evaluate(spline, times):
        return spline(np.clip(times, -32, 68))

    def waves(self, t, stretch, delay, slow_width):
        spike_t = t / stretch
        slow_t = self.anchor + (t - self.anchor - delay) / slow_width
        spike = self._evaluate(self.spike, spike_t)
        slow = self._evaluate(self.slow, slow_t)
        return spike, slow


class _TemplateBank:
    def __init__(self, morphology, length, gram):
        from itertools import product
        from scipy.fft import rfft

        time = np.arange(length)
        time = np.where(time <= length // 2, time, time - length)
        self.parameters = np.array(list(product(
            (0.64, 0.81, 1., 1.24, 1.52), (-6., 0., 7.),
            (0.80, 1.16), (0.52, 0.91, 1.38))))
        templates = []
        for width, delay, slow_width, ratio in self.parameters:
            spike, slow = morphology.waves(time, width, delay, slow_width)
            templates.append(spike + ratio * slow)
        self.spectra = rfft(np.asarray(templates), axis=-1)
        self.norm = np.sqrt(np.maximum(_spectral_sum(abs(self.spectra) ** 2 * gram, length),
                                       1e-10))
        self.filters = self.spectra.conj() / self.norm[:, None]
        width, delay, slow_width, ratio = self.parameters.T
        self.penalty = (np.log(width) / .34) ** 2 + (delay / 8) ** 2
        self.penalty += (np.log(slow_width) / .38) ** 2 + (np.log(ratio) / .5) ** 2


def _spectral_sum(product, length):
    return (2 * product[..., 1:-1].real.sum(axis=-1) +
            product[..., 0].real + product[..., -1].real) / length


def _event_fit(morphology, residual, gram, length, coordinates, center, amplitude,
               shape, noise):
    """Locally refine the two lobes using the multichannel likelihood."""
    from scipy.fft import rfft
    from scipy.optimize import minimize

    def loss(parameters):
        shift, width, delay, slow_width, ratio, gain = parameters
        times = coordinates - (center + shift)
        spike_t = times / width
        slow_t = morphology.anchor + (times - morphology.anchor - delay) / slow_width
        spike = morphology._evaluate(morphology.spike, spike_t)
        slow = morphology._evaluate(morphology.slow, slow_t)
        spike_derivative = morphology.spike(np.clip(spike_t, -32, 68), 1)
        slow_derivative = morphology.slow(np.clip(slow_t, -32, 68), 1)
        wave = spike + ratio * slow
        slow_gradient = ratio * slow_derivative / slow_width
        spike_gradient = spike_derivative / width
        gradients = np.stack((
            -gain * (spike_gradient + slow_gradient),
            -gain * spike_gradient * spike_t,
            -gain * slow_gradient,
            -gain * slow_gradient * (slow_t - morphology.anchor),
            gain * slow,
            wave,
        ))
        spectra = rfft(np.vstack((gain * wave, gradients)), axis=-1)
        value = spectra[0]
        error = value * gram - residual
        prior = (parameters - (0., 1., 0., 1., 1., 0.)) * prior_weight
        objective = _spectral_sum(value.conj() * (error - residual), length) / 2
        gradient = _spectral_sum(spectra[1:].conj() * error, length)
        return objective + prior @ (parameters - (0., 1., 0., 1., 1., 0.)) / 2, gradient + prior

    prior_weight = noise ** 2 / np.array([4., .32, 8., .34, .48, 85.]) ** 2
    start = np.array([0., *shape, np.clip(amplitude, 0., 130.)])
    # Optimize parameters on comparable scales to make the small fit well conditioned.
    units = np.array([2., .25, 7., .3, .4, 28.])
    bounds = np.array([(-4., 4.), (.49, 1.83), (-14., 19.), (.55, 1.70),
                       (.20, 2.05), (0., 130.)])
    bounds = bounds / units[:, None]

    def scaled_loss(parameters):
        value, derivative = loss(parameters * units)
        return value, derivative * units

    fit = minimize(scaled_loss, start / units, jac=True, bounds=bounds, method="L-BFGS-B",
                   options={"maxiter": 26, "ftol": 2e-6})
    shift, width, delay, slow_width, ratio, gain = fit.x * units
    spike, slow = morphology.waves(coordinates - center - shift, width, delay, slow_width)
    return gain * (spike + ratio * slow), center + shift, fit.x[1:5] * units[1:5], gain


def reconstruct(features, maps, prototype):
    """Estimate the two sources using covariance-weighted template pursuit."""
    from scipy.fft import irfft, rfft
    from scipy.ndimage import gaussian_filter1d

    voltages = np.asarray(features, dtype=np.float64)
    batch, channels, samples = voltages.shape
    length = 1280
    pad = (length - samples) // 2
    coordinates = np.arange(length) - pad
    # Remove only the very slow baseline before fitting, and avoid an abrupt
    # discontinuity between the recorded epoch and the FFT padding.
    voltages = voltages - gaussian_filter1d(voltages, 65, axis=-1, mode="nearest")
    precision = _noise_precision(voltages, length)
    padded = np.pad(voltages, ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    edge = np.sin(np.linspace(0, np.pi / 2, pad)) ** 2
    padded[:, :, :pad] *= edge
    padded[:, :, -pad:] *= edge[::-1]
    observed = rfft(padded, axis=-1)
    projections = np.einsum("cs,fcd->sdf", maps, precision)
    gram = np.einsum("sdf,dr->srf", projections, maps)
    matched = np.einsum("sdf,bdf->bsf", projections, observed)
    morphology = [_Morphology(row) for row in prototype]
    banks = [_TemplateBank(morphology[s], length, gram[s, s].real) for s in range(2)]
    output = np.zeros((batch, 2, samples))

    reference = np.argmin(np.sum((banks[0].parameters - [1, 0, 1, 1]) ** 2, axis=1))
    nominal = np.stack([irfft(matched[:, s] * banks[s].filters[reference], n=length)[
        :, pad:pad + samples] for s in range(2)], axis=1)
    noise = np.median(np.abs(nominal - np.median(nominal, axis=-1, keepdims=True)),
                      axis=(0, 2)) / 0.67449
    noise = np.maximum(noise, 0.70)

    for epoch in range(batch):
        residual = matched[epoch].copy()
        events = []
        blocked = np.zeros((2, samples), dtype=bool)
        local_noise = np.median(np.abs(nominal[epoch] - np.median(
            nominal[epoch], axis=-1, keepdims=True)), axis=-1) / 0.67449
        noise_epoch = np.maximum(noise, 0.72 * local_noise)
        for _ in range(16):
            best = (0.,)
            for side, bank in enumerate(banks):
                score = irfft(residual[side] * bank.filters, n=length)[:, pad:pad + samples]
                evidence = np.maximum(score / noise_epoch[side], 0.) ** 2 - bank.penalty[:, None]
                evidence[:, blocked[side]] = -np.inf
                template, center = np.unravel_index(evidence.argmax(), evidence.shape)
                if evidence[template, center] > best[0]:
                    best = (evidence[template, center], side, template, center,
                            score[template, center] / bank.norm[template])
            if best[0] < 4.55 ** 2:
                break
            _, side, template, center, amplitude = best
            bank = banks[side]
            blocked[side, max(0, center - 9):center + 10] = True
            if amplitude < 10.0:
                continue
            wave, center, shape, amplitude = _event_fit(
                morphology[side], residual[side], gram[side, side].real, length,
                coordinates, center, amplitude, bank.parameters[template], noise_epoch[side])
            transformed = rfft(wave)
            residual -= gram[:, side] * transformed
            events.append((side, wave, transformed, center, shape, amplitude))

        # A stronger event can partly absorb a simultaneous weaker event.
        # Refit each against the residual with the other events held fixed.
        for _ in range(2 if len(events) > 1 else 0):
            for index, (side, wave, transformed, center, shape, amplitude) in enumerate(events):
                residual += gram[:, side] * transformed
                wave, center, shape, amplitude = _event_fit(
                    morphology[side], residual[side], gram[side, side].real, length,
                    coordinates, center, amplitude, shape, noise_epoch[side])
                transformed = rfft(wave)
                residual -= gram[:, side] * transformed
                events[index] = (side, wave, transformed, center, shape, amplitude)
        for side, wave, _, _, _, _ in events:
            output[epoch, side] += wave[pad:pad + samples]

    return np.clip(output, -130., 130.)
PY
python3 - <<'PY'
p='model/decoder.py';s=open(p).read()
s=s.replace('0.002 * values.diff(n=2)', '0.009 * values.diff(n=2)').replace('optimize(raw, raw_error, 18)', 'optimize(raw, raw_error, 28)')
s=s.replace('0.075 * diagonal + 0.035 * diagonal.mean(axis=1, keepdims=True) + 0.045','0.095 * diagonal + 0.060 * diagonal.mean(axis=1, keepdims=True) + 0.12')
s=s.replace('(hz / 52) ** 8','(hz / 30) ** 8')
s=s.replace('(0.64, 0.81, 1., 1.24, 1.52), (-6., 0., 7.),\n            (0.80, 1.16), (0.52, 0.91, 1.38)', '(0.64, 0.81, 1., 1.24, 1.55), (-6., 1., 8.),\n            (1.,), (0.60, 1.0, 1.46)')
s=s.replace('prior_weight = noise ** 2 / np.array([4., .32, 8., .34, .48, 85.]) ** 2','prior_weight = noise ** 2 / np.array([5., .34, 8., .35, .46, 110.]) ** 2')
s=s.replace('padded = np.pad(voltages, ((0, 0), (0, 0), (pad, pad)), mode="reflect")','''padded = np.pad(voltages, ((0, 0), (0, 0), (pad, pad)), mode="edge")
    # Extend a local baseline on both sides to avoid reflected transients.
    padded[:, :, :pad-4] = np.median(voltages[:, :, :21], axis=-1, keepdims=True)
    padded[:, :, -pad+4:] = np.median(voltages[:, :, -21:], axis=-1, keepdims=True)
    for j, blend in enumerate((.22, .49, .75, .93)):
        padded[:, :, pad - 4 + j] = ((1 - blend) * padded[:, :, pad - 5]
                                     + blend * voltages[:, :, 0])
        padded[:, :, -pad + 3 - j] = ((1 - blend) * padded[:, :, -pad + 4]
                                       + blend * voltages[:, :, -1])''')
s=s.replace('    for epoch in range(batch):','''    precision_observed = np.einsum("fcd,bdf->bcf", precision, observed)
    for epoch in range(batch):''')
s=s.replace('        for _ in range(16):','        for _ in range(20):')
s=s.replace('            if amplitude < 10.0:\n                continue','''            if amplitude < 10.0:
                continue
            if not _spatial_support(morphology[side], bank.parameters[template][0],
                                    center, coordinates, precision, precision_observed[epoch],
                                    maps, side, noise_epoch[side]):
                continue''')
n=s.index('\ndef reconstruct')
s=s[:n]+'''
def _spatial_support(morphology, width, center, coordinates, precision, observation,
                     maps, side, noise):
    """Check that a sharp deflection is supported across the scalp."""
    from scipy.fft import rfft

    length = len(coordinates)
    spike = morphology.waves(coordinates - center, width, 0., 1.)[0]
    spectrum = rfft(spike)
    information = _spectral_sum(precision.transpose(1, 2, 0) * abs(spectrum) ** 2, length)
    response = _spectral_sum(observation * spectrum.conj(), length)
    mapped = information @ maps
    map_information = maps.T @ mapped + np.eye(2) * 1e-8
    fit = np.linalg.solve(map_information, maps.T @ response)
    residual = response - mapped @ fit
    inverse = np.linalg.inv(map_information)
    significance = fit[side] / np.sqrt(inverse[side, side]) / noise
    mismatch = np.sqrt(max(residual @ np.linalg.solve(
        information + np.eye(8) * 1e-8, residual), 0.)) / noise
    leverage = information.diagonal() - (mapped @ inverse * mapped).sum(axis=1)
    correction = (mapped @ inverse)[:, side] * residual / np.maximum(leverage, 1e-8)
    robust_significance = (fit[side] - np.maximum(correction.max(), 0.))
    robust_significance /= np.sqrt(inverse[side, side]) * noise
    return (significance > max(2.65, 0.49 * mismatch)
            and robust_significance > max(1.85, 0.30 * mismatch))

'''+s[n:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='model/decoder.py'
s=open(p).read();s=s.replace('def _first_layer():','def _encoder_constants():')
s=s.replace('    return table, torch.fft.rfft(coarse), torch.fft.rfft(impulse)','''    conditions = []
    kernels = []
    for layer in model.layers:
        taps, _ = layer.layer.kernel(L=1000)
        impulse_full = torch.zeros(16, 2048)
        impulse_full[:, :1000] = taps[0]
        impulse_full[:, -1000:] = taps[1].flip(-1)
        impulse_full[:, 0] += layer.layer.D[0]
        kernels.append(torch.fft.rfft(impulse_full))
        conditions.append(layer.cond_linear(model.calc_cond(torch.ones_like(labels), labels))[0])
    return table, torch.fft.rfft(coarse), torch.fft.rfft(impulse), model, kernels, conditions''')
s=s.replace('    table, coarse_kernel, raw_kernel = _first_layer()','    table, coarse_kernel, raw_kernel, model, kernels, conditions = _encoder_constants()')
s=s.replace('    raw = optimize(raw, raw_error, 28).numpy().reshape(voltage_shape)','''    raw = optimize(raw, raw_error, 18)
    observations = torch.from_numpy(np.ascontiguousarray(tokens.transpose(1, 0, 4, 3, 5, 2)))
    observations = observations.reshape(3, -1, 2, 8, 250)
    averages = observations[:, :, 0].transpose(-1, -2).contiguous()
    spreads = observations[:, :, 1].transpose(-1, -2).contiguous()
    scales = (averages * (1 - averages)).clamp_min(.13).reciprocal()

    def all_layers_error(values):
        activity = model.in_layer(values.unsqueeze(-1))
        objective = 0.
        for i, (layer, kernel, bias) in enumerate(zip(model.layers, kernels, conditions)):
            projected = layer.pre_layer(layer.prenorm1(activity) + bias)
            if i == 2:
                projected = projected[..., :8]
                kernel = kernel[:8]
            transformed = torch.fft.rfft(projected.transpose(-1, -2).contiguous(), n=2048)
            voltage = torch.fft.irfft(transformed * kernel, n=2048)[..., :1000].transpose(-1, -2)
            gate = voltage[..., :8].sigmoid()
            if i < 2:
                activity = activity + layer.linear_next(gate * voltage[..., 8:].tanh())
            spread, average = torch.std_mean(gate.unflatten(1, (250, 4)), dim=2)
            objective = objective + ((average - averages[i]) * scales[i]).square().mean()
            objective = objective + .65 * ((spread - spreads[i]) * scales[i]).square().mean()
        return objective + .002 * values.diff(n=2).square().mean()

    raw = optimize(raw.requires_grad_(), all_layers_error, 26).numpy().reshape(voltage_shape)''')
open(p,'w').write(s)
PY
sed -i 's/all_layers_error, 26/all_layers_error, 7/' model/decoder.py
sed -i 's/^def recover_leads(tokens):/@torch.enable_grad()\ndef recover_leads(tokens):/' model/decoder.py
python3 - <<'PY'
p='model/decoder.py'
s=open(p).read()
j=s.index('\nclass _Morphology')
s=s[:j]+'''
def _recurring_maps(voltages, maps):
    """Find sharp, repeated scalp patterns outside the calibrated source space."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    if len(voltages) < 4:
        return []
    band = gaussian_filter1d(voltages, 1.6, axis=-1) - gaussian_filter1d(
        voltages, 5.0, axis=-1)
    vectors = band.transpose(0, 2, 1).reshape(-1, 8)
    size = np.linalg.norm(vectors, axis=1)
    weights = np.minimum(1., (2.7 * np.median(size) + .01) / (size + .01)) ** 2
    covariance = (vectors.T * weights) @ vectors / weights.sum()
    values, bases = np.linalg.eigh(covariance + np.eye(8) * .15)
    whitening = (bases / np.sqrt(values)) @ bases.T
    whitened = band.transpose(0, 2, 1) @ whitening
    source_space = whitening @ maps
    target_projection = source_space @ np.linalg.pinv(source_space)
    unexplained = whitened - whitened @ target_projection
    strength = np.linalg.norm(unexplained, axis=-1)
    snapshots, epochs = [], []
    for epoch, trace in enumerate(strength):
        peaks, _ = find_peaks(trace, height=3.8, distance=15)
        peaks = peaks[np.argsort(trace[peaks])[-18:]]
        snapshots.extend(whitened[epoch, peaks])
        epochs.extend([epoch] * len(peaks))
    if len(snapshots) < 12:
        return []
    snapshots = np.asarray(snapshots)
    epochs = np.asarray(epochs)
    directions = snapshots / np.linalg.norm(snapshots, axis=1, keepdims=True)
    correlations = directions @ directions.T
    clusters = abs(correlations) > .94
    scores = np.sum(clusters, axis=1)
    learned = []
    for _ in range(2):
        best = np.argmax(scores)
        cluster = clusters[best]
        if scores[best] < 12:
            break
        scores[cluster] = 0
        if len(np.unique(epochs[cluster])) < 6:
            continue
        oriented = directions[cluster] * np.sign(correlations[best, cluster, None])
        direction = np.mean(oriented, axis=0)
        if np.linalg.norm(direction - target_projection @ direction) < .48:
            continue
        scalp = np.linalg.solve(whitening, direction)
        scalp /= np.linalg.norm(scalp)
        if np.linalg.norm(scalp - maps @ (np.linalg.pinv(maps) @ scalp)) > .31:
            learned.append(scalp)
    return learned


def _discount_recurring(precision, nuisance):
    """Reduce the influence of recurring patterns in the matched likelihood."""
    hz = np.linspace(0, 100, len(precision))
    attenuation = .96 / (1 + (hz / 39) ** 6)
    for scalp in nuisance:
        projected = precision @ scalp
        denominator = np.maximum((projected @ scalp).real, 1e-10)
        precision -= (attenuation / denominator)[:, None, None] * (
            projected[:, :, None] * projected[:, None, :].conj())
    return precision

'''+s[j:]
s=s.replace('    precision = _noise_precision(voltages, length)','''    nuisance = _recurring_maps(voltages, maps)
    precision = _discount_recurring(_noise_precision(voltages, length), nuisance)''')
s=s.replace('    return np.clip(output, -130., 130.)','''    output = np.clip(output, -130., 130.)
    if np.any(np.abs(np.diff(output, axis=-1)) > 65.):
        time = np.arange(samples) * 64.999
        above = np.maximum(np.maximum.accumulate(output + time, axis=-1) - time,
                           np.maximum.accumulate((output - time)[..., ::-1], axis=-1)[
                               ..., ::-1] + time)
        below = np.minimum(np.minimum.accumulate(output - time, axis=-1) + time,
                           np.minimum.accumulate((output + time)[..., ::-1], axis=-1)[
                               ..., ::-1] - time)
        output = (above + below) / 2
    return output''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='model/decoder.py'
s=open(p).read()
s=s.replace('def reconstruct(features, maps, prototype):\n    """Estimate the two sources using covariance-weighted template pursuit."""\n    from scipy.fft import irfft, rfft','def prepare_subject(voltages, maps):\n    """Fuse leads into a subject-specific spatial likelihood."""\n    from scipy.fft import rfft')
s=s.replace('    voltages = np.asarray(features, dtype=np.float64)\n    batch, channels, samples = voltages.shape','    voltages = np.asarray(voltages, dtype=np.float64)\n    samples = voltages.shape[-1]')
s=s.replace('    coordinates = np.arange(length) - pad\n    # Remove', '    # Remove')
idx=s.index('    morphology = [_Morphology(row) for row in prototype]')
s=s[:idx]+'''    precision_observed = np.einsum("fcd,bdf->bcf", precision, observed)
    return matched, gram, precision, precision_observed, samples


def reconstruct(features, maps, prototype):
    """Estimate the two sources using covariance-weighted template pursuit."""
    from scipy.fft import irfft, rfft

    matched, gram, precision, precision_observed, samples = features
    batch, _, frequencies = matched.shape
    length = 2 * (frequencies - 1)
    pad = (length - samples) // 2
    coordinates = np.arange(length) - pad
'''+s[idx:]
s=s.replace('    precision_observed = np.einsum("fcd,bdf->bcf", precision, observed)\n    for epoch', '    for epoch')
a=s.index('        for _ in range(20):')
b=s.index('            if best[0]',a)
s=s[:a]+'''        evidence = None
        for _ in range(20):
            if evidence is None:
                scores = [irfft(residual[side] * bank.filters, n=length)[
                    :, pad:pad + samples] for side, bank in enumerate(banks)]
                evidence = [
                    np.maximum(scores[side] / noise_epoch[side], 0.) ** 2
                    - bank.penalty[:, None] for side, bank in enumerate(banks)
                ]
            best = (0.,)
            for side, bank in enumerate(banks):
                evidence[side][:, blocked[side]] = -np.inf
                template, center = np.unravel_index(evidence[side].argmax(), evidence[side].shape)
                if evidence[side][template, center] > best[0]:
                    best = (evidence[side][template, center], side, template, center,
                            scores[side][template, center] / bank.norm[template])
'''+s[b:]
s=s.replace('            residual -= gram[:, side] * transformed\n            events.append', '            residual -= gram[:, side] * transformed\n            evidence = None\n            events.append')
s=s.replace('''        for _ in range(2 if len(events) > 1 else 0):
            for index, (side, wave, transformed, center, shape, amplitude) in enumerate(events):
''','''        centers = np.array([event[3] for event in events])
        distances = abs(centers[:, None] - centers)
        neighbors = (distances <= 85).sum(axis=1) > 1
        for _ in range(2):
            for index in np.flatnonzero(neighbors):
                side, wave, transformed, center, shape, amplitude = events[index]
''')
open(p,'w').write(s)
p='model/classifier.py';s=open(p).read().replace('from .decoder import recover_leads','from .decoder import prepare_subject, recover_leads').replace('return voltages','return prepare_subject(voltages, maps)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='model/decoder.py';s=open(p).read()
s=s.replace('max(2.65, 0.49 * mismatch)', 'max(3.50, 0.63 * mismatch)').replace('max(1.85, 0.30 * mismatch)', 'max(2.50, 0.40 * mismatch)')
s=s.replace('if best[0] < 4.55 ** 2:', 'if best[0] < 5.05 ** 2:')
s=s.replace('if amplitude < 10.0:', 'if amplitude < 11.5:')
s=s.replace('noise ** 2 / np.array([5., .34, 8., .35, .46, 110.])', 'noise ** 2 / np.array([5., .34, 6.5, .29, .36, 110.])')
s=s.replace('        for side, wave, _, _, _, _ in events:\n            output[epoch, side] += wave[pad:pad + samples]','''        for side, wave, _, _, _, amplitude in events:
            confidence = np.clip((amplitude - 11.) / 29., 0., 1.)
            output[epoch, side] += (0.81 + 0.19 * confidence) * wave[pad:pad + samples]''')
s=s.replace('        if np.linalg.norm(scalp - maps @ (np.linalg.pinv(maps) @ scalp)) > .31:\n            learned.append(scalp)','''        if np.linalg.norm(scalp - maps @ (np.linalg.pinv(maps) @ scalp)) > .31:
            if all(abs(scalp @ previous) < .94 for previous in learned):
                learned.append(scalp)''')
open(p,'w').write(s)
PY
test "$(wc -l < model/decoder.py)" = 492
python3 - <<'PY'
p='model/decoder.py';s=open(p).read()
i=s.index('\ndef prepare_subject(')
s=s[:i]+'''
def _restore_flat_contacts(voltages, maps):
    """Interpolate a contact only during sustained suppression of its activity."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    band = voltages - gaussian_filter1d(voltages, 4., axis=-1)
    local = np.sqrt(gaussian_filter1d(band ** 2, 9., axis=-1))
    typical = np.median(local, axis=-1, keepdims=True)
    relative = local / np.maximum(typical, .1)
    suppressed = relative < .16
    # Require nearby leads to show ongoing activity and the attenuation to
    # persist beyond the duration of an isolated sharp transient.
    active = (relative > .43).sum(axis=1, keepdims=True) >= 4
    sustained = minimum_filter1d(suppressed & active, 23, axis=-1)
    if not sustained.any():
        return voltages
    blend = gaussian_filter1d(sustained.astype(float), 6., axis=-1)
    repaired = voltages.copy()
    for lead in np.nonzero(sustained.any(axis=(0, 2)))[0]:
        others = np.arange(8) != lead
        available = maps[others]
        if np.linalg.matrix_rank(available) < 2:
            continue
        use = np.linalg.pinv(available).T @ maps[lead]
        if np.linalg.norm(use) > 2.0:
            continue
        predicted = np.einsum("c,bct->bt", use, voltages[:, others])
        repaired[:, lead] += blend[:, lead] * (predicted - voltages[:, lead])
    return repaired

'''+s[i:]
s=s.replace('    voltages = np.asarray(voltages, dtype=np.float64)\n    samples','    voltages = _restore_flat_contacts(np.asarray(voltages, dtype=np.float64), maps)\n    samples')
s=s.replace('    if noise', '    if noise')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='model/decoder.py';s=open(p).read()
s=s.replace('    zero = torch.zeros((1, 250))','''    # Initialize at the pool rate using the local linear response to voltage.
    # The nonlinear fit accounts for gain changes away from that baseline.
    zero = torch.zeros((1, 250))''')
s=s.replace('    raw = optimize(raw, raw_error, 18)\n    observations','''    raw = optimize(raw, raw_error, 18)
    # Later layers provide different temporal views of the same pool, which
    # help distinguish waveforms with similar first-layer means and spreads.
    observations''')
s=s.replace('    if np.any(np.abs(np.diff(output, axis=-1)) > 65.):\n        time', '''    if np.any(np.abs(np.diff(output, axis=-1)) > 65.):
        # Midpoint of the slope-limited upper and lower envelopes.
        time''')
open(p,'w').write(s)
PY
sed -i 's/all_layers_error, 7/all_layers_error, 5/' model/decoder.py

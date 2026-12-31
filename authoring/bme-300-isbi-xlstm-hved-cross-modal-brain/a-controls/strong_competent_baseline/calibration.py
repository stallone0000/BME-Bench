"""Separate circular phase replicas, receiver gain and local magnitude noise."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter
from threadpoolctl import ThreadpoolController


def receive_fit(signal, atlas, basis, peripheral, sigma):
    # Log magnitude has negligible mean bias at high SNR. Fit the field on
    # normal tissue, rejecting spatially coherent changes as well as outliers.
    ratio = np.log(np.maximum(signal, 0.03) / atlas).ravel()
    w = peripheral
    for _ in range(4):
        wb = basis * w
        beta = np.linalg.solve(wb @ basis.T, wb @ ratio)
        field = basis.T @ beta
        residual = (ratio - field).reshape(signal.shape) * atlas
        trend = uniform_filter(residual, 3)
        w = peripheral / (1 + (trend.ravel() / (0.55 * sigma + 0.006)) ** 4)
        w /= 1 + (residual.ravel() / (3 * sigma + 0.008)) ** 2
    return field.reshape(signal.shape), w


def deghost(signal, atlas, basis, peripheral, sigma):
    # Regress wrapped copies of a denoised scan against the peripheral
    # residual. Project both sides off the tangent space of the gain fit
    # so that a global gain change cannot pose as a shifted replica.
    field, w = receive_fit(signal, atlas, basis, peripheral, sigma)
    model = atlas * np.exp(field)
    design = basis * model.ravel()
    weighted = design * w
    smooth = gaussian_filter(signal, 0.62)
    n = signal.shape[1]
    shifts = np.arange(2, n - 1)
    replicas = np.stack([np.roll(smooth, int(k), axis=1).ravel() for k in shifts])
    coeff = np.linalg.solve(weighted @ design.T, weighted @ replicas.T)
    replicas -= coeff.T @ design
    residual = w * (signal - model).ravel()
    dot = replicas @ residual
    energy = np.einsum("ij,ij,j->i", replicas, replicas, w)
    half = len(shifts) // 2
    # Symmetric pairs share a coefficient. Never double-count Nyquist.
    cross = np.einsum("ij,ij,j->i", replicas[:half], replicas[::-1][:half], w)
    energy = np.r_[energy, (energy + energy[::-1])[:half] + 2 * cross]
    dot = np.r_[dot, (dot + dot[::-1])[:half]]
    score = dot**2 / (energy + 0.01)
    k = score.argmax()
    if score[k] < 20 * sigma**2:
        return signal
    dy = int(shifts[k % len(shifts)])
    pair = k >= len(shifts)

    def replica(x):
        shifted = np.roll(x, dy, axis=1)
        if pair:
            shifted += np.roll(x, -dy, axis=1)
        return shifted

    # Fixed-point inversion of the circular mixing. Refine the amplitude
    # using the unmixed template to remove errors-in-variables attenuation.
    clean = signal
    for _ in range(2):
        template = replica(gaussian_filter(clean, 0.62)).ravel()
        template -= np.linalg.solve(weighted @ design.T, weighted @ template) @ design
        amp = (template @ residual) / ((template * w) @ template + 0.01)
        amp = np.clip(amp, -0.18, 0.18)
        for _ in range(4):
            clean = signal - amp * replica(clean)
    return clean


@ThreadpoolController().wrap(limits=1, user_api="blas")
def correct(scan, atlas, present, noise):
    shape = scan.shape[1:]
    coords = np.indices(shape, dtype="f")
    coords = coords * 2 / (np.array(shape, dtype="f")[:, None, None, None] - 1) - 1
    z, y, x = coords
    basis = np.stack(
        [np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x, y * y, z * z]
    ).reshape(10, -1)
    peripheral = np.clip(((coords**2).sum(0) - 0.68) * 4, 0, 1).ravel()
    diff, sd = torch.zeros_like(scan), torch.ones_like(scan)
    for channel in np.flatnonzero(present.numpy()):
        a = atlas[channel].numpy()
        raw = scan[channel].numpy()
        sigma = noise[channel].item()
        # Fit log gain before debiasing. Estimate quadrature variance on
        # high-frequency residuals, bounding contamination at tissue edges.
        clean = deghost(raw, a, basis, peripheral, sigma)
        field, _ = receive_fit(clean, a, basis, peripheral, sigma)
        gain = np.exp(-field.clip(-0.55, 0.55))
        residual = raw - a / gain
        hp = residual - uniform_filter(residual, 3)
        scale = np.sqrt(uniform_filter(hp * hp, 5).clip(0)) * 1.02
        scale = np.clip(scale, 0.68 * sigma, 1.42 * sigma)
        # E[M^2] = A^2 + 2 sigma^2. For a noisy amplitude sample, retain
        # one real-noise variance so its mean is unbiased to second order.
        corrected = np.sqrt(np.maximum(0.0001, raw * raw - scale**2))
        diff[channel] = torch.from_numpy((clean + (corrected - raw)) * gain - a)
        sd[channel] = torch.from_numpy(np.hypot(scale * gain, 0.012))
    return diff.clamp(-2, 2), sd.clamp(0.005, 1)

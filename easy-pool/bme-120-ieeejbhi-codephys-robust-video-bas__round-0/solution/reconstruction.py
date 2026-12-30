"""Joint photometric calibration and pulse reconstruction for a binned sensor."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


def basis(n):
    return CubicSpline(np.linspace(0, 299, n), np.eye(n), bc_type="natural")(np.arange(300))


def fit(X, w, z, penalty):
    # X can be shared or batched. Final axis of z is the observation axis.
    A = X.swapaxes(-1, -2) * w[..., None, :]
    return np.linalg.solve(A @ X + np.diag(penalty), A @ z[..., None])[..., 0]


def smooth(y, w, dof=45):
    b = basis(dof)
    return b @ fit(b, w, y, np.full(dof, 0.035))


def zscore(a):
    return (a - a.mean()) / max(a.std(), 1.0e-8)


def persistence(H, lag):
    H = H.copy()
    for i in range(1, len(H)):
        H[i] += lag[i] * (H[i - 1] - H[i])
    return H


def separate(rgb, reference, response, lag):
    ref = reference.ravel()
    live = np.isfinite(rgb[:, 0, 0, 0])
    od = -1000 * np.log(np.where(live[:, None, None, None], rgb, 0.5).astype(float)).reshape(
        300, -1, 3
    )
    od -= np.median(od[live], axis=0)
    od[~live] = 0
    achromatic, color, gloss = (
        od @ np.linalg.inv(np.array([[1.0, 1.0, 1.0], response, [1.0, 0.0, -1.0]]))
    ).transpose(2, 0, 1)
    x, y = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    x, y = x.ravel(), y.ravel()
    surf = np.stack([np.ones_like(x), x, y, x * y, x**2 - 0.43, y**2 - 0.43], 1)
    # A heavily masked tile may have a biased median in all three bands.
    # Recenter with a joint mode estimate relative to the diffuse field.
    dc = np.stack([achromatic, color, gloss], 2)
    dc -= np.median(dc, axis=1, keepdims=True)
    scale = np.array([26.0, 26.0, 14.0])
    for _ in range(6):
        p = live[:, None] / (1 + np.sum((dc / scale) ** 2, axis=2)) ** 2
        center = (dc * p[..., None]).sum(0) / p.sum(0)[:, None]
        dc -= center
        achromatic -= center[:, 0]
        color -= center[:, 1]
        gloss -= center[:, 2]
    gloss[~live] = color[~live] = achromatic[~live] = 0
    soft = live[:, None] / (1 + (np.abs(gloss) / 45) ** 4)
    # Reflected highlights (and masks) also disrupt the local diffuse level.
    shade = achromatic.copy()
    shade -= np.median(shade, axis=1, keepdims=True)

    def low(x):
        return gaussian_filter1d(x, 3, axis=0)

    shading = low(shade)
    soft /= 1 + (shading / 36) ** 6 + (low(gloss) / 20) ** 6
    soft /= 1 + (shade / 52) ** 6 + (gloss / 28) ** 6
    w = soft.copy()
    # Keep local drift slower than the lowest cardiac fundamental.
    drift = basis(11)
    gain = np.where(ref, 0.0, 4.0)
    nuisance = np.zeros_like(color)
    # Alternately explain the common field, the time-invariant tile responses,
    # and each tile's slow baseline. Anchor the pulse against the passive pads.
    # A smooth field can have substantial curvature even on the outer tiles.
    ridge = [0.001] * 6 + [0.12]
    for i in range(20):
        X = np.column_stack((surf, gain))
        coef = fit(X, w, color - nuisance, ridge)
        light = coef[:, :6] @ surf.T
        confidence = np.minimum(1.0, w.sum(1) / 40)
        pulse = smooth(coef[:, 6], confidence, 85)
        pulse = zscore(pulse)
        if i == 10:
            phase_fit = harmonic(pulse, confidence, lag)
            pulse = zscore(persistence(phase_fit, lag))
        elif i > 10:
            pulse = 0.35 * pulse + 0.65 * zscore(persistence(phase_fit, lag))
        H = np.broadcast_to(np.column_stack((drift, pulse)), (64, 300, 12))
        B = np.concatenate((H, gloss.T[:, :, None]), axis=2)
        B[reference.ravel(), :, -2] = 0
        beta = fit(B, w.T, (color - light).T, [0.35] * 11 + [0.8, 65.0])
        beta[ref, -2] = 0.0
        beta[:, -1] = np.clip(beta[:, -1], -1.0, 1.0)
        gain = np.clip(beta[:, -2], 0, 12)
        nuisance = drift @ beta[:, :11].T + gloss * beta[:, -1]
        residual = color - light - nuisance - pulse[:, None] * gain
        scale = np.median(np.abs(residual[live])) * 1.48
        w = soft / (1 + (residual / max(2.8 * scale, 4.0)) ** 2) ** 1.65
    # Information for the shared pulse after marginalizing the nuisance field.
    X = np.column_stack((surf, gain))
    A = X.T * w[:, None, :]
    cov = np.linalg.inv(A @ X + np.diag(ridge))
    raw = ((cov[:, -1:, :] @ A)[:, 0, :] * (color - nuisance)).sum(axis=1)
    wt = 1 / cov[:, -1, -1]
    wt = np.where(live, wt / np.median(wt[live]), 0)
    return raw, wt, soft, color - light, gloss


def harmonic(raw, w, lag):
    # Coarse chirp search followed by variable-phase, variable-amplitude fit.
    t = (np.arange(300) - 150) / 30
    H = persistence(np.eye(300), lag)
    y = raw - smooth(raw, w, 12)
    slopes = np.arange(-0.15, 0.151, 0.01)
    spectra = np.fft.fft((w * y)[None] * np.exp(-1j * np.pi * slopes[:, None] * t**2), n=1500)
    j, k = np.unravel_index(np.abs(spectra[:, 38:135]).argmax(), (len(slopes), 97))
    theta = np.pi * (2 * (k + 38) * 0.02 * t + slopes[j] * t * t)
    theta += np.angle(np.sum(w * y * np.exp(-1j * theta)))
    # Periodic shape plus a smooth residual baseline. Penalize rapid changes
    # in angular velocity and in pulsatile amplitude during frame loss.
    P = basis(19)
    A = basis(9)
    D = basis(9)
    scale = np.std(y[w > 0])
    y = raw / max(scale, 0.1)
    init = np.r_[np.zeros(19), np.full(9, 1.29), np.zeros(6 + 9)]
    prior = np.zeros((17 + 7 + 6 + 9, len(init)))
    prior[:17, :19] = 0.75 * np.diff(np.eye(19), 2, axis=0)
    prior[17:24, 19:28] = 1.25 * np.diff(np.eye(9), 2, axis=0)
    prior[24:30, 28:34] = np.diag([1, 1, 2, 2, 4, 4])
    prior[30:, 34:] = 0.45 * np.eye(9)

    def model(z):
        angle = theta + P @ z[:19]
        amp = A @ z[19:28]
        a = angle[:, None] * np.arange(2, 5)
        co, si = np.cos(a), np.sin(a)
        R = np.column_stack([co, si])
        dR = np.column_stack([-si, co]) * [2, 3, 4, 2, 3, 4]
        shape = np.cos(angle) + R @ z[28:34]
        der = -np.sin(angle) + dR @ z[28:34]
        wave = amp * shape
        J = np.column_stack([P * (amp * der)[:, None], A * shape[:, None], R * amp[:, None]])
        return wave, J

    def fun(z):
        return np.r_[(H @ model(z)[0] + D @ z[34:] - y) * np.sqrt(w), prior @ z]

    def jac(z):
        return np.vstack([np.column_stack([H @ model(z)[1], D]) * np.sqrt(w[:, None]), prior])

    res = least_squares(fun, init, jac=jac, max_nfev=25, ftol=1e-6, method="lm")
    return zscore(model(res.x)[0])


def measure(rgb, reference, response, lag):
    raw, wt, soft, data, gloss = separate(rgb, reference, response, lag)
    pulse = harmonic(raw, wt, lag)
    hp = persistence(pulse, lag)
    # Keep local drift slower than the lowest cardiac fundamental.
    drift = basis(11)
    H = np.broadcast_to(np.column_stack((drift, hp)), (64, 300, 12))
    B = np.concatenate((H, gloss.T[:, :, None]), axis=2)
    w = soft.copy()
    B[reference.ravel(), :, -2] = 0
    for _ in range(12):
        beta = fit(B, w.T, data.T, [0.3] * 11 + [1.0, 25.0])
        beta[reference.ravel(), -2] = 0
        beta[:, -1] = np.clip(beta[:, -1], -1.0, 1.0)
        g = np.clip(beta[:, -2], 0.001, 11.999)
        traces = data - drift @ beta[:, :11].T - gloss * beta[:, -1]
        err = traces - hp[:, None] * g
        scale = np.maximum(3.0, 2.8 * 1.48 * np.median(np.abs(err[wt > 0])))
        w = soft / (1 + (err / scale) ** 2) ** 1.55
    # Pool weakly observed sites towards the measured tissue distribution.
    keep = np.clip((w.sum(0) - 25) / 88, 0, 1)
    prior = np.median(g[~reference.ravel()])
    g = keep * g + (1 - keep) * prior
    g[reference.ravel()] = 0.001
    # Preserve tile-wise contributions, plus independent precision and
    # field-marginalized measurements in the first two channels.
    skin = ~reference.ravel()
    contribution = traces * w
    contribution *= (g @ g) / np.maximum(w @ (g * g), 1)[:, None]
    contribution[:, ~skin] = 0
    live = np.flatnonzero(skin)
    out = np.column_stack([raw, wt, contribution[:, live], np.zeros((300, 14))])
    return out.reshape(300, 8, 8), np.log(g / (12 - g)).reshape(8, 8)


def estimate(codec, traces, gain, lag):
    x = traces.reshape(300, -1)
    g = gain[gain > 0]
    pooled = x[:, 2 : 2 + len(g)] @ g / (g @ g)
    a, b = x[:, 0], x[:, 1]
    pooled *= np.std(a[b > 0]) / max(np.std(pooled[b > 0]), 1.0e-5)
    pulse = harmonic(0.7 * a + 0.3 * pooled, b, lag)
    return refine(codec, pulse)


def local_rates(batch):
    # Interpolate spectral peaks on a one bpm grid for sub-bin precision.
    frames = np.lib.stride_tricks.sliding_window_view(batch, 120, axis=1)[:, ::30]
    centered = frames - frames.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * np.hanning(120), 1800)) ** 2
    k = power[..., 40:181].argmax(-1) + 40
    left, mid, right = np.take_along_axis(
        power, k[..., None] + np.arange(-1, 2), axis=-1
    ).transpose(2, 0, 1)
    offset = (right - left) / np.maximum(2 * (2 * mid - left - right), 1e-10)
    return np.clip(k + offset, 40, 180)


def refine(codec, pulse):
    # Search nearby smooth timing adjustments through the actual hard readout.
    # Penalize spectral shifts, distortion and movement in the learned space.
    import torch

    velocity = np.gradient(pulse)
    rng = np.random.default_rng(0)
    jitter = rng.normal(size=(64, 16)) @ basis(16).T
    trials = np.vstack([pulse, pulse + 0.035 * jitter * velocity / velocity.std()])
    trials -= trials.mean(1, keepdims=True)
    trials /= trials.std(1, keepdims=True)
    with torch.no_grad():
        wave, scores, _ = codec(torch.tensor(trials, dtype=torch.float32))
        codes = codec.codebook(scores.argmax(1)).view(len(trials), -1).numpy()
    decoded = wave.double().numpy()
    decoded -= decoded.mean(1, keepdims=True)
    decoded /= decoded.std(1, keepdims=True)
    shift = local_rates(decoded) - local_rates(pulse[None])
    cost = np.mean(shift**2, axis=1) + 0.35 * np.max(shift**2, axis=1)
    cost += 5 * np.mean((decoded - pulse)**2, axis=1)
    cost += 0.7 * np.mean((codes - codes[0])**2, axis=1) / codes.var()
    return trials[cost.argmin()]

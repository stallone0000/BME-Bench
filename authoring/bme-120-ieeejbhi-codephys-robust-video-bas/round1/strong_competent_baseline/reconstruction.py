"""Robust two-pass field calibration, rank-one consensus and chirplet tracking."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt


def norm(x):
    return (x - x.mean()) / max(x.std(), 1e-8)


def solve(x, w, y, ridge):
    a = x.T * w[:, None, :]
    return np.linalg.solve(a @ x + np.diag(ridge), a @ y[..., None])[..., 0]


def band(x):
    return sosfiltfilt(butter(3, [0.62, 6], btype="bandpass", fs=30, output="sos"), x, axis=0)


def clean(rgb, reference, response):
    t = np.arange(len(rgb))
    live = np.isfinite(rgb[:, 0, 0, 0])
    rgb = rgb.reshape(len(rgb), 64, 3)
    d = -1000 * np.log(rgb[live].astype(float))
    d -= np.median(d, axis=0)
    _, z, g = (d @ np.linalg.inv(np.array([[1, 1, 1], response, [1, 0, -1]]))).transpose(2, 0, 1)
    shade = d.mean(-1)
    shade -= np.median(shade, axis=1, keepdims=True)
    w = 1 / (
        1
        + (shade / 45) ** 4
        + (g / 25) ** 4
        + ((z - np.median(z, axis=1, keepdims=True)) / 42) ** 4
    )
    x, y = np.mgrid[-1:1:8j, -1:1:8j].reshape(2, 64)
    design = np.stack([x * 0 + 1, x, y, x * y, x * x, y * y], 1)
    ref = reference.ravel()
    X = design[ref]
    k = np.zeros(64)
    # Estimate residual color coupling and fit a robust response surface
    # through the passive optical reference samples.
    for _ in range(5):
        f = z - g * k
        rw = w[:, ref]
        for _ in range(5):
            coef = solve(X, rw, f[:, ref], [0.04, 0.15, 0.15, 0.8, 0.8, 0.8])
            resid = f[:, ref] - coef @ X.T
            rw = w[:, ref] / np.maximum(1, abs(resid) / 8)
        signal = z - coef @ design.T
        fitw = w / np.maximum(1, abs(signal - g * k) / 12)
        k = np.clip((fitw * signal * g).sum(0) / ((fitw * g * g).sum(0) + 600), -1, 1)
    z = signal - g * k
    good = (w > 0.16) & (abs(z) < 28)
    full = np.zeros((300, 64))
    for i in range(64):
        keep = good[:, i]
        if keep.sum() > 5:
            full[:, i] = np.interp(t, t[live][keep], z[keep, i])
    weights = np.zeros_like(full)
    weights[live] = w * good
    return band(full), weights, live


def measure(rgb, reference, response, lag):
    y, w, live = clean(rgb, reference, response)
    active = ~reference.ravel()
    w[:, ~active] = 0
    sig = norm(np.median(y[:, active], axis=1))
    g = np.zeros(64)
    for i in range(12):
        if i:
            residual = y - sig[:, None] * g
            mad = np.maximum(1.5, np.median(abs(residual[live]), 0) * 1.48)
            ww = w / (1 + (residual / (2.5 * mad)) ** 2)
        else:
            ww = w
            mad = np.ones(64)
        g = np.clip((sig[:, None] * ww * y).sum(0) / ((ww * sig[:, None] ** 2).sum(0) + 0.5), 0, 12)
        precision = ww / mad**2
        den = precision @ (g * g)
        recon = np.divide((precision * y) @ g, den, out=np.zeros(300), where=den > 1e-6)
        sig = norm(np.interp(np.arange(300), np.flatnonzero(live), recon[live]))
    # Regress calibrated amplitudes against the blurred harmonic reconstruction.
    clean_wave = track(sig, lag, live)
    sensor = blur(clean_wave, lag)
    g = np.clip(
        (sensor[:, None] * ww * y).sum(0) / ((ww * sensor[:, None] ** 2).sum(0) + 0.5),
        0.001,
        11.999,
    )
    traces = precision * y
    traces[:, np.flatnonzero(~active)[:2]] = np.c_[precision @ (g * g), live]
    return traces.reshape(300, 8, 8), np.log(g / (12 - g)).reshape(8, 8)


def blur(x, lag):
    y = x.copy()
    for t in range(1, len(x)):
        y[t] += lag[t] * (y[t - 1] - y[t])
    return y


def track(s, lag, live):
    # Soft L1 fit of harmonic amplitudes and instantaneous frequency.
    t = (np.arange(300) - 150) / 30
    c = np.arange(-0.16, 0.161, 0.01)
    spectrum = abs(
        np.fft.fft(s[None, :] * live * np.exp(-1j * np.pi * c[:, None] * t * t), n=1500)
    )[:, 36:140]
    i, j = np.unravel_index(spectrum.argmax(), spectrum.shape)
    phase = (j + 36) * 0.02 * 2 * np.pi * t + c[i] * np.pi * t * t
    phase += np.angle(np.sum(live * s * np.exp(-1j * phase)))

    def spline(n):
        return CubicSpline(np.linspace(t.min(), t.max(), n), np.eye(n), bc_type="natural")(t)

    P = spline(11)
    A = spline(7)
    H = blur(np.eye(300), lag)

    def evaluate(v):
        angle = phase + P @ v[:11]
        amp = A @ v[11:18]
        multipliers = np.array([2, 3, 4])
        h = angle[:, None] * multipliers
        feat = np.c_[np.cos(h), np.sin(h)]
        derivative = np.c_[-np.sin(h) * multipliers, np.cos(h) * multipliers]
        shape = np.cos(angle) + feat @ v[18:]
        jac = np.c_[
            P * (amp * (-np.sin(angle) + derivative @ v[18:]))[:, None],
            A * shape[:, None],
            feat * amp[:, None],
        ]
        return amp * shape, jac

    R = np.zeros((20, 24))
    R[:9, :11] = np.diff(np.eye(11), n=2, axis=0)
    R[9:14, 11:18] = np.diff(np.eye(7), n=2, axis=0)
    R[14:, 18:] = np.eye(6) * 1.5

    def fun(v):
        return np.r_[(H @ evaluate(v)[0] - s)[live], R @ v]

    def jac(v):
        return np.vstack([(H @ evaluate(v)[1])[live], R])

    v = least_squares(
        fun,
        np.r_[np.zeros(11), np.full(7, 1.35), np.zeros(6)],
        jac=jac,
        loss="soft_l1",
        f_scale=0.65,
        max_nfev=36,
    ).x
    return norm(evaluate(v)[0])


def estimate(traces, gain, lag):
    g = gain.ravel()
    data = traces.reshape(300, -1)
    den, live = data[:, g == 0][:, :2].T
    good = (live > 0) & (den > 1e-6)
    sig = np.interp(np.arange(300), np.flatnonzero(good), (data @ g)[good] / den[good])
    return track(norm(sig), lag, good)

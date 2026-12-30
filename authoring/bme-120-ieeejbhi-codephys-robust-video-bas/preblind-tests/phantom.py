"""Deterministic optical bench. No reference arrays enter the submitted process."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# bpm, excursion, pulse depth, spectral wash, tilt, scatter, read rms,
# contamination count, max frame hole, persistence, shoulder, modulation
CASES = {
    "relight": (78, 12, 5.8, 18, 6, 5, 1.7, 22, 4, 0.25, 0.28, 0.13),
    "recovery": (124, 33, 5.5, 7, 4, 6, 2.1, 28, 7, 0.38, 0.19, 0.18),
    "low_flow": (68, 10, 2.7, 7, 3, 4, 1.8, 20, 4, 0.26, 0.31, 0.16),
    "rotation": (91, 14, 5.8, 8, 10, 12, 1.5, 38, 5, 0.35, 0.32, 0.12),
    "dark": (103, 16, 5.1, 5, 3, 4, 3.9, 21, 5, 0.37, 0.19, 0.14),
    "flicker": (76, 8, 4.7, 20, 8, 9, 1.8, 19, 6, 0.22, 0.24, 0.19),
    "occlusion": (86, 19, 5.1, 6, 5, 6, 1.6, 95, 6, 0.26, 0.28, 0.13),
    "persistence": (132, 17, 6.0, 5, 3, 8, 1.8, 22, 6, 0.65, 0.21, 0.16),
    "codec_loss": (88, 11, 5.6, 8, 4, 5, 1.7, 23, 16, 0.41, 0.14, 0.11),
    "respiration": (63, 9, 6.0, 6, 6, 7, 1.9, 28, 9, 0.22, 0.36, 0.28),
    "glare": (113, 20, 5.2, 7, 4, 16, 1.5, 23, 6, 0.38, 0.24, 0.16),
    "combined": (99, 17, 4.4, 9, 7, 8, 2.1, 52, 10, 0.48, 0.26, 0.20),
}


def generate(j, subject):
    rnd = np.random.default_rng([21930, j, subject])
    u, n = rnd.uniform, rnd.normal
    bpm, exc, depth, wash, tilt, scatter, noise, count, hole, persist, shoulder, mod = list(
        CASES.values()
    )[j]
    t = np.arange(300) / 30

    def sine(hz):
        return np.sin(2 * np.pi * hz * t + u(0, 6.28))

    f = (
        bpm
        + u(-6, 6)
        + exc * ((t - 5) / 5 * (-1) ** subject + 0.34 * sine(u(0.13, 0.26)))
        + 2 * sine(0.4)
    ) / 60
    phase = u(0, 6.28) + 2 * np.pi * np.cumsum(f) / 30
    echo = u(0.5, 1.9)
    pulse = (
        np.cos(phase)
        + (shoulder + 0.03 * sine(0.19)) * np.cos(2 * phase - echo)
        + u(0.075, 0.16) * np.cos(3 * phase - echo * 1.7 + u(-0.5, 0.5))
        + u(0.014, 0.06) * np.cos(4 * phase - echo * 2.4)
    )
    pulse *= 1 + mod * sine(u(0.17, 0.31)) + 0.04 * sine(0.48)
    pulse = (pulse - pulse.mean()) / pulse.std()

    x, y = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    x, y = x.ravel(), y.ravel()
    ref = np.zeros(64, bool)
    for row in range(0, 8, 2):
        for col in range(0, 8, 2):
            ref[(row + rnd.integers(2)) * 8 + col + rnd.integers(2)] = True
    flow = gaussian_filter(n(size=(8, 8)), 0.95).ravel()
    gain = depth * np.clip(
        0.83 + 0.29 * (1 - x * x - y * y) + 0.21 * flow / flow.std() + n(0, 0.09, 64), 0.09, 1.63
    )
    gain[rnd.choice(64, 9, replace=False)] *= u(0, 0.13, 9)
    gain[ref] = 0
    response = np.array([u(0.17, 0.39), 1.0, u(0.38, 0.7)])
    white = np.ones(3)
    cross = np.array([1.0, 0.0, -1.0])

    # Tissue absorption, reflected color of moving surfaces and local shading.
    # Camera temporal smoothing acts on the entire log exposure.
    def texture(m, scale):
        a = gaussian_filter1d(n(size=(300, m)), scale, axis=0)
        return a / a.std(axis=0)

    drift = texture(64, 19) * 5
    motion = texture(5, 2.0) @ n(size=(5, 64)) / 2.24
    motion += sine(u(0.8, 2.4))[:, None] * n(size=64)
    scatter_signal = scatter * (motion * 0.65 + 0.43 * texture(64, 2.8)) + 0.4 * drift
    k = u(-0.92, 0.92, 64)
    local = pulse[:, None] * gain + k * scatter_signal + drift
    grey = 34 * texture(1, 6) + 11 * motion + 27 * sine(0.26)[:, None]
    # Spatially varying illuminant in the pulse chromaticity subspace.
    tone = texture(6, 2.1)
    tone[:, 0] += 1.25 * sine(bpm / 60 + u(-0.22, 0.22))
    tone[:, 1:3] += 0.6 * texture(2, 7)
    if j == 5:
        tone[:, 0] += 1.6 * sine(bpm / 60 + 0.24)
    field = (tone * [wash, tilt, tilt, 0.34 * tilt, 0.34 * tilt, 0.34 * tilt]) @ np.array(
        [x * 0 + 1, x, y, x * y, x * x, y * y]
    )
    od = (
        (local + field)[..., None] * response
        + scatter_signal[..., None] * cross
        + grey[..., None] * white
    )
    lag = np.clip(persist * (0.83 + 0.17 * sine(0.41)), 0, 0.68)
    lag[0] = 0
    for i in range(1, 300):
        od[i] += lag[i] * (od[i - 1] - od[i])
    base = u(0.58, 1.05, (64, 1)) * np.array([0.62, 0.43, 0.33]) * u(0.89, 1.1, (64, 3))
    light = base * np.exp(-od / 1000)
    # Finite support of a moving mask or highlight, partial-volume blending.
    for event in range(count):
        start = rnd.integers(0, 286)
        duration = int(rnd.integers(6, 42))
        ix = slice(start, start + duration)
        dist = (x - u(-1, 1)) ** 2 + (y - u(-1, 1)) ** 2
        blend = np.exp(-dist / (2 * u(0.075, 0.21) ** 2)) * u(0.13, 0.85)
        envelope = np.sin(np.linspace(0, np.pi, duration))[: len(t[ix])] ** 2
        light[ix] += envelope[:, None, None] * blend[None, :, None] * (u(0.1, 0.9, 3) - light[ix])
    light += n(size=light.shape) * noise * 0.42 / 1000 * np.sqrt(light / 0.42)
    rgb = np.round(np.clip(light, 0.001, 1) * 4095) / 4095
    for loc in (55, 144, 228):
        a = loc + rnd.integers(-26, 27)
        rgb[a : a + rnd.integers(hole // 2, hole + 1)] = np.nan
    inputs = dict(
        rgb=rgb.astype("f").reshape(300, 8, 8, 3),
        reference=ref.reshape(8, 8),
        response=response.copy(),
        lag=lag,
    )
    return inputs, pulse, gain.reshape(8, 8)

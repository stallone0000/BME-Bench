import numpy as np
from scipy.ndimage import gaussian_filter, shift
from scipy.fft import fftn, ifftshift, fftshift

SHAPE = (24, 32, 12)
# R, noise, registration, dropout, transients, temporal width, time order, PSF
PROTOCOLS = [
    (8, 0.008, 1, 0.06, 0, 0.90, 1, 0.46),
    (10, 0.009, 2, 0.09, 1, 0.80, 1, 0.60),
    (12, 0.007, 1, 0.06, 1, 0.73, 1, 0.38),
    (8, 0.014, 2, 0.09, 2, 0.94, 1, 0.58),
    (9, 0.008, 2, 0.14, 1, 0.76, -1, 0.48),
    (7, 0.012, 1, 0.18, 2, 0.62, 1, 0.35),
    (10, 0.007, 2, 0.12, 2, 1.1, 1, 0.68),
    (8, 0.010, 2, 0.08, 3, 0.68, -1, 0.54),
    (12, 0.009, 2, 0.06, 1, 0.91, 1, 0.62),
    (7, 0.010, 2, 0.15, 2, 1.0, -1, 0.41),
    (9, 0.012, 1, 0.12, 1, 0.69, 1, 0.48),
    (10, 0.009, 2, 0.10, 2, 0.78, 1, 0.52),
]
axes = np.indices(SHAPE)
x, y, z = [(a - (n - 1) / 2) / (n / 2) for a, n in zip(axes, SHAPE)]


def encode(image, maps):
    return fftshift(
        fftn(
            ifftshift(image[:, None] * maps, axes=(-3, -2, -1)),
            axes=(-3, -2, -1),
            norm="ortho",
        ),
        axes=(-3, -2, -1),
    )


def _fourier_noise(
    image: np.ndarray, bands: list[tuple[float, float]], rng: np.random.Generator
) -> np.ndarray:
    kspace = np.fft.fftshift(np.fft.fftn(image))
    grid = np.ogrid[tuple(slice(-(n // 2), n - n // 2) for n in image.shape)]
    distance = sum((axis / (n / 2)) ** 2 for axis, n in zip(grid, image.shape))
    real_amplitude = np.abs(kspace.real).max()
    imag_amplitude = np.abs(kspace.imag).max()
    for ratio, width in bands:
        real = rng.normal(scale=real_amplitude * ratio, size=image.shape)
        imag = rng.normal(scale=imag_amplitude * ratio, size=image.shape)
        kspace += (real + 1j * imag) * np.exp(-0.5 * distance / width**2)
    return np.fft.ifftn(np.fft.ifftshift(kspace))


def _phase(
    magnitude: np.ndarray, vessel: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    vessel_signal = _fourier_noise(
        magnitude,
        [
            (rng.uniform(1.0, 3.0), rng.uniform(0.01, 0.05)),
            (rng.uniform(0.0001, 0.001), 2.0),
        ],
        rng,
    )
    background = _fourier_noise(magnitude, [(rng.uniform(0.1, 0.25), 2.0)], rng)
    return np.angle(np.where(vessel, vessel_signal, background)).astype(np.float32)


def tree(rng, spread, loss, width, order):
    static = np.zeros(SHAPE)
    dynamic = np.zeros((4, *SHAPE))

    # Smoothly bent bifurcating vessels, with delay accumulating along each path.
    def branch(start, end, radius, amp, arrival, duration, level, visibility):
        bend = rng.normal(size=3) * [1.25, 1.4, 0.61]
        n = 28
        line = np.zeros(SHAPE)
        delay = np.zeros(SHAPE)
        for s in np.linspace(0, 1, n):
            p = start * (1 - s) + end * s + 4 * s * (1 - s) * bend
            d = sum((a - b) ** 2 for a, b in zip(axes, p))
            value = np.exp(-0.5 * d / radius**2)
            delay = np.where(value > line, arrival + s * duration, delay)
            line = np.maximum(line, value)
        line *= amp
        if visibility != "flow":
            np.maximum(static, line, out=static)
        if visibility != "survey":
            curve = np.exp(
                -0.5 * ((np.arange(4)[:, None, None, None] - delay) / width) ** 2
            )
            np.maximum(dynamic, line * curve * rng.uniform(0.81, 1.16), out=dynamic)
        if level:
            for side in [-1, 1]:
                dest = end + [
                    side * rng.uniform(2, 6),
                    rng.uniform(5, 9),
                    rng.uniform(-3, 3),
                ]
                dest = np.clip(dest, [2, 1, 1.4], [21, 30, 9.6])
                v = "both"
                if level == 1 and rng.random() < loss * 2.5:
                    v = rng.choice(["survey", "flow"])
                branch(
                    end,
                    dest,
                    radius * 0.79,
                    amp * rng.uniform(0.64, 0.91),
                    arrival + duration,
                    rng.uniform(0.55, 1.24),
                    level - 1,
                    v,
                )

    for j in range(3):
        p = np.array([5 + 7 * j, 2.4, 5.5]) + rng.uniform(-1, 1, 3) * [1, 1, 2.6]
        q = p + rng.uniform(-1, 1, 3) * [2, 1, 1.5] + [0, 9, 0]
        branch(
            p,
            q,
            rng.uniform(0.72, 0.98),
            rng.uniform(0.85, 1.12),
            rng.uniform(-0.55, 0.45),
            rng.uniform(0.60, 1.10),
            2,
            "both",
        )
    static[[0, -1]] = 0
    dynamic[:, :2] = 0
    dynamic[:, -2:] = 0
    bias = np.exp(0.13 * x - 0.11 * z + 0.08 * y * x)
    static = static * bias + rng.normal(0, 0.009, SHAPE)
    static = np.maximum(static, 0)
    mag = gaussian_filter(dynamic, [0, *spread]) * bias
    mag[:, [0, -1]] = 0
    return static, mag[::order].copy()


def plane(rng, accel):
    Y, Z = np.indices(SHAPE[1:])
    r = ((Y - 16) / 16) ** 2 + ((Z - 6) / 6) ** 2
    m = (Y >= 14) & (Y < 18) & (Z >= 5) & (Z < 7)
    w = (0.07 + r) ** (-0.87)
    for _ in range(round(m.size / accel) - m.sum()):
        j, k = np.unravel_index(
            rng.choice(m.size, p=((~m) * w).ravel() / w[~m].sum()), m.shape
        )
        m[j, k] = True
        w *= 1 - np.exp(-0.5 * ((Y - j) ** 2 / 2.2 + (Z - k) ** 2))
    return m


def sample(i, seed):
    rng = np.random.default_rng(seed)
    accel, noise, offset, loss, bad, width, order, blur = PROTOCOLS[i]
    spread = blur * np.array([0.87, 1, 1.18])
    pairs = [tree(rng, spread, loss, width, order) for _ in range(3)]
    survey, mag = pairs.pop()
    delta = rng.uniform(-offset, offset, 3) * [1, 1, 0.65]
    survey = shift(survey, delta, order=3).clip(0)
    phase = rng.normal() + rng.normal(size=3) @ np.stack([x, y, z]).reshape(3, -1)
    phase = phase.reshape(SHAPE) * 0.55 + 0.21 * np.sin(3 * x + y - z)
    peak = mag.max(0)
    phase += 0.08 * _phase(peak, peak > 0.06, rng)
    phase = phase + rng.normal(size=(4, 1, 1, 1)) * 0.15
    truth = (mag * np.exp(1j * phase)).astype("complex64")
    coils = []
    for a in rng.uniform(0, 1) + np.arange(4) * np.pi / 2:
        cx, cy = np.sin(a), np.cos(a)
        amp = np.exp(0.85 * (cx * x + cy * y) + rng.uniform(-0.48, 0.48) * z)
        coils.append(amp * np.exp(1j * (cx * y - cy * x + rng.normal() * 0.53 * z + a)))
    maps = np.stack(coils)
    maps = (maps / np.linalg.norm(maps, axis=0)).astype("complex64")
    mask = np.stack([plane(rng, accel) for _ in range(4)])
    bg = (0.95 + 0.12 * y + 0.05 * np.cos(5 * x + z)) * (
        x * x + y * y + 0.18 * z * z < 1.05
    )
    tissue = bg * np.exp(1j * phase)

    def thermal():
        return (
            noise
            / 2
            * (rng.normal(size=(4, 4, *SHAPE)) + 1j * rng.normal(size=(4, 4, *SHAPE)))
        )

    control = encode(tissue + truth, maps) + thermal()
    label = encode(tissue, maps) + thermal()
    for frame, m in enumerate(mask):
        for j, k in rng.permutation(np.argwhere(m))[:bad]:
            # Readout bursts shared by subsets of receiver channels.
            control[frame, :, :, j, k] += (
                rng.normal(size=(4, 1))
                * rng.uniform(0.14, 0.26)
                * (rng.normal(size=24) + 1j * rng.normal(size=24))
            )
    scan = dict(
        control=(control * mask[:, None, None]).astype("complex64"),
        label=(label * mask[:, None, None]).astype("complex64"),
        maps=maps,
        mask=mask,
        sigma=np.float32(noise),
        survey=survey.astype("f"),
        examples=np.stack([p[0] for p in pairs]).astype("f"),
        targets=np.stack([p[1] for p in pairs]).astype("f"),
    )
    return scan, truth

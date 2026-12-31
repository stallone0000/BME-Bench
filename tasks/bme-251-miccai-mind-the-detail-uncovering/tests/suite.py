"""Longitudinal, retrospectively undersampled knee acquisitions."""

import numpy as np
from scipy.ndimage import zoom
from knee import draw_knee, simulate_coils

H, W = 96, 128
Y, X = np.mgrid[:H, :W]
v, u = 2 * Y / (H - 1) - 1, 2 * X / (W - 1) - 1
# phase encodes, angular layout, receiver noise, bias, short axis, tilt, contrast, coil count
REGIMES = [
    (23, "random", 0.0019, 0.014, 0.70, 0.4, 0.18, 3),
    (16, "comb", 0.0020, 0.012, 0.89, 0.6, 0.19, 3),
    (19, "left", 0.0024, 0.016, 0.85, 1.0, 0.20, 4),
    (18, "right", 0.0017, 0.019, 0.62, 0.2, 0.21, 3),
    (21, "random", 0.0030, 0.010, 0.94, 1.0, 0.17, 4),
    (17, "comb", 0.0017, 0.021, 0.71, 0.9, 0.22, 4),
    (25, "left", 0.0024, 0.021, 0.58, 0.5, 0.21, 3),
    (20, "random", 0.0025, 0.018, 1.1, 1.0, 0.16, 3),
    (16, "right", 0.0022, 0.014, 0.93, 0.3, 0.19, 4),
    (22, "comb", 0.0022, 0.019, 0.65, 0.2, 0.17, 3),
    (19, "random", 0.0020, 0.021, 0.83, 1.0, 0.18, 4),
    (18, "left", 0.0019, 0.018, 0.78, 0.6, 0.20, 3),
]


def ft(a):
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(a, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def samples(seed, n):
    for j, (lines, layout, noise, bias, width, angle, contrast, c) in enumerate(REGIMES):
        rng = np.random.default_rng([seed, j])
        knee = zoom(draw_knee(rng, False), (H / 320, W / 320), order=1)
        sens = simulate_coils(c).numpy()
        sens = zoom(sens, (1, H / 320, W / 320), order=1)
        for i in range(n):
            rand = rng.uniform
            maps = np.roll(sens, rng.integers(c), axis=0) * np.exp(
                rng.normal(size=(c, 1, 1)) * 0.15 + 1j * rand(-1, 1, (c, 1, 1)) * u
            )
            maps = (maps / np.linalg.norm(maps, axis=0)).astype("complex64")
            base = np.maximum(0.01, np.roll(knee, rng.integers(-2, 3), axis=0))
            phase = np.exp(1j * (rand(-1, 1) * u + rand(-1, 1) * v + rand(-0.7, 0.7) * u * v))
            prior = (base * (1 + 0.1 * u**2) * phase).astype("complex64")
            drift = sum(
                (a + 1j * b) * z
                for (a, b), z in zip(rng.normal(size=(6, 2)), [1, u, v, u * v, u * u, v * v])
            )
            drift += 0.5 * np.sin(rand(1, 3) * u + rand(-2, 2) * v + rand(-3, 3)) * (1 + 1j)
            offset = prior * bias * drift / 2
            background = prior + offset * min(1, 1.65 / np.linalg.norm(offset))
            mask = np.zeros(W, np.float32)
            mask[61:67] = 1
            choices = np.flatnonzero(mask == 0)
            if layout == "comb":
                extra = choices[
                    ((np.arange(lines - 6) + rand()) * len(choices) / (lines - 6)).astype(int)
                ]
            else:
                prob = 1 + {"random": 0, "left": -0.72, "right": 0.72}[layout] * u[0, choices]
                extra = rng.choice(choices, lines - 6, False, p=prob / prob.sum())
            mask[extra] = 1
            centers = [
                (x + rng.integers(-2, 3), y + rng.integers(-3, 4))
                for y in [39, 61]
                for x in [40, 64, 88]
            ]
            rng.shuffle(centers)
            boxes = np.array([[x - 7, y - 7, x + 8, y + 8] for x, y in centers])
            change = np.zeros_like(background)
            active = []
            for x, y in centers[:4]:
                dx, dy = X - x - rand(-2.8, 2.8), Y - y - rand(-2.6, 2.6)
                theta = rand(-angle, angle) * np.pi / 2
                cs, sn = np.cos(theta), np.sin(theta)
                a = (dx * cs + dy * sn) / (width * rand(0.85, 1.15))
                b = (dy * cs - dx * sn) / rand(1.55, 2.25)
                patch = (abs(X - x) <= 7) & (abs(Y - y) <= 7)
                active.append(patch)
                amp = contrast * rand(0.82, 1.18)
                if base[y, x] > 0.43 and rand() < 0.65:
                    amp = -amp
                curved = a + rand(-0.18, 0.18) * (b * b - 0.5)
                profile = np.exp(-0.5 * (curved**2 + b * b))
                shoulder = np.exp(-0.5 * ((a - rand(-1.5, 1.5)) ** 2 + (b - rand(-1.2, 1.2)) ** 2))
                fraction = rand(0.0, 0.22)
                change += amp * phase * ((1 - fraction) * profile + fraction * shoulder) * patch
            truth = background + change
            thermal = (
                (rng.normal(size=maps.shape) + 1j * rng.normal(size=maps.shape))
                * noise
                / np.sqrt(2)
            )
            kspace = ((ft(maps * truth) + thermal) * mask).astype("complex64")
            rng.shuffle(boxes)
            yield (
                j,
                dict(prior=prior, kspace=kspace, maps=maps, mask=mask, boxes=boxes),
                truth,
                change,
                active,
            )


def metrics(inputs, pair, truth, change, active):
    assert pair.dtype == np.complex64 and pair.shape == (2, H, W) and np.isfinite(pair).all()
    pair = pair.astype(np.complex128)
    mag = np.linalg.norm
    radius = max(mag(x - inputs["prior"]) for x in pair)
    residual = [mag(ft(x * inputs["maps"]) * inputs["mask"] - inputs["kspace"]) for x in pair]
    region = np.logical_or.reduce(active)
    scale = mag(change)
    err = pair.mean(0) - truth

    def edges(z):
        return np.concatenate(
            [
                np.diff(z, axis=d)[
                    np.take(region, range(z.shape[d] - 1), axis=d)
                    & np.take(region, range(1, z.shape[d]), axis=d)
                ]
                for d in (0, 1)
            ]
        )

    spread = []
    for m in active:
        f = np.sort([np.vdot(change[m], (x - truth)[m]).real / mag(change[m]) ** 2 for x in pair])
        spread.append(np.max(np.abs(f - [-0.2, 0.2])))
    return [
        mag(err[region]) / scale,
        mag(edges(err)) / mag(edges(change)),
        mag((pair - truth)[:, ~region]) / (np.sqrt(2) * scale),
        np.mean(spread),
        max(residual) / scale,
    ], [radius, max(residual)]

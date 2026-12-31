"""Synthetic closed LA body in a co-registered material frame."""

import numpy as np
from scipy.spatial import ConvexHull


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def mechanics(x, f, y):
    # Independent physical oracle. Extend the triangle deformation gradient
    # isometrically along the normal, in global coordinates.
    def edges(p):
        d = p[..., f[:, 1:], :] - p[..., f[:, :1], :]
        n = np.cross(d[..., 0, :], d[..., 1, :])
        return np.concatenate([d, unit(n)[..., None, :]], axis=-2), n

    a, n0 = edges(x)
    b, n1 = edges(y)
    Ft = np.linalg.inv(a) @ b
    strain = (Ft @ Ft.swapaxes(-1, -2) - np.eye(3)) / 2
    trace = np.trace(strain, axis1=-1, axis2=-2)
    major = 0.5 * (
        trace + np.sqrt(np.maximum(0, 2 * (strain**2).sum((-1, -2)) - trace**2))
    )
    area = np.linalg.norm(n0, axis=-1) / 2
    projected = (n1 * n0).sum(-1) / (4 * area**2)
    return strain, major, area, projected


# Geometry, pump amplitude, regional lag, focal impairment, gradient spread,
# tracking noise, slab bias, bad matches, blind cone and incremental jitter.
PROFILES = [
    (1.00, 1.0, 0.5, 0.65, 0.46, 0.15, 0.13, 0.06, 0.32, 0.09),  # ordinary reservoir
    (
        1.16,
        0.55,
        0.7,
        0.42,
        0.42,
        0.16,
        0.15,
        0.05,
        0.36,
        0.08,
    ),  # dilated, poor filling
    (
        1.04,
        0.85,
        1.5,
        0.55,
        0.50,
        0.15,
        0.12,
        0.06,
        0.30,
        0.08,
    ),  # asynchronous contraction
    (0.92, 1.1, 0.6, 0.85, 0.45, 0.16, 0.13, 0.07, 0.42, 0.09),  # focal stiffness
    (
        1.11,
        0.91,
        0.8,
        0.62,
        0.29,
        0.16,
        0.12,
        0.05,
        0.34,
        0.09,
    ),  # weak tangential texture
    (1.03, 0.95, 0.8, 0.62, 0.45, 0.21, 0.14, 0.08, 0.28, 0.11),  # low contrast
    (0.94, 0.88, 0.8, 0.50, 0.48, 0.16, 0.32, 0.06, 0.31, 0.09),  # slab drift
    (1.07, 0.92, 0.7, 0.64, 0.48, 0.16, 0.16, 0.15, 0.29, 0.09),  # false matches
    (1.10, 0.89, 0.7, 0.66, 0.46, 0.16, 0.13, 0.07, 0.62, 0.09),  # local dropout
    (0.98, 0.78, 1.1, 0.70, 0.51, 0.15, 0.16, 0.06, 0.29, 0.14),  # temporal jitter
    (1.08, 0.72, 1.2, 0.75, 0.36, 0.18, 0.23, 0.08, 0.40, 0.10),  # delayed hypokinetic
    (1.01, 1.0, 0.9, 0.77, 0.42, 0.17, 0.21, 0.10, 0.49, 0.10),  # partial occlusion
]


def generate(seed, regime, rep):
    r = np.random.default_rng([seed, regime, rep])
    size, pump, lag, scar, texture, noise, drift, bad, hole, jitter = PROFILES[regime]
    n = int(r.integers(200, 265))
    i = r.permutation(n)
    z = (2 * i + 1) / n - 1
    angle = i * 2.39996323 + r.uniform(-3, 3)
    q = unit(
        np.stack(
            [np.cos(angle) * np.sqrt(1 - z * z), np.sin(angle) * np.sqrt(1 - z * z), z],
            1,
        )
        + r.normal(0, 0.021, (n, 3))
    )
    f = ConvexHull(q).simplices.copy()
    a, b, c = q[f].transpose(1, 0, 2)
    reverse = (np.cross(b - a, c - a) * a).sum(1) < 0
    f[reverse] = f[reverse, ::-1]
    radii = np.array([22.0, 18.0, 20.0]) * size * r.uniform(0.94, 1.06, 3)
    x = q * radii
    x[:, 0] += 2 * q[:, 1] * q[:, 2]
    x[:, 1] += 2.1 * q[:, 0] ** 2
    x[:, 2] += 2.6 * np.minimum(q[:, 2] + 0.5, 0) ** 2
    x -= x.mean(0)
    normal = unit(q / radii)
    t = np.arange(20.0)[:, None]

    def wave(s, booster=0.40):
        return np.interp(
            s % 20,
            [0, 1, 4, 7, 8, 9, 11, 13, 15, 16, 18, 19, 20],
            [
                0,
                0.05,
                0.52,
                0.97,
                1,
                0.95,
                0.61,
                booster,
                booster,
                booster + 0.035,
                0.14,
                0.035,
                0,
            ],
        )

    def center(d):
        return d - d.mean(axis=1, keepdims=True)

    # Right-handed axes, +y anterior and +z superior.
    strength = 1.75 + 0.51 * q[:, 1] - 0.55 * q[:, 2]
    base = strength[:, None] * q + 0.30 * np.cross([0, 0, 1], q)
    atlas = center(wave(t)[..., None] * base)

    # Smooth individual variation in chamber mechanics with regional time shifts.
    def field(width, k):
        centers = unit(r.normal(size=(40, 3)))
        W = np.exp((q @ centers.T - 1) / width**2)
        return unit(W) @ r.normal(size=(40, k))

    timing = lag * (0.49 * field(0.82, 1).T + 0.42 * r.normal())
    pulse = wave(t - timing, r.uniform(0.27, 0.54))
    pulse -= pulse[:1].copy()
    focus = unit(r.normal(size=3))
    defect = np.exp((q @ focus - 1) / r.uniform(0.28, 0.43) ** 2)
    mod = 1 + 0.14 * field(0.62, 1) - scar * defect[:, None]
    motion = pump * base * mod + 0.29 * field(0.60, 3)
    late = np.exp(-0.5 * ((t - r.uniform(14, 16)) / 1.85) ** 2)
    late -= late[:1].copy()
    truth = center(pulse[..., None] * motion + late[..., None] * 0.185 * field(0.49, 3))
    spacing = r.uniform([1.3, 1.3, 1.8], [1.85, 1.85, 2.5])
    points = x / spacing + [32, 32, 24]
    x = points * spacing
    _, mean, _, _ = mechanics(x, f, x + atlas)
    std = 0.019 + 0.25 * np.abs(mean)
    # Signed image-gradient tracks. Each slice group has a shared
    # frame-specific offset in the absolute correlation measurements.
    group = np.digitize(q[:, 2], np.linspace(-0.75, 0.75, 7))
    direction = r.normal(size=(20, n, 3, 3))
    direction[:, :, :2] = direction[:, :, :2] * texture + normal[:, None, :] * r.choice(
        [-1, 1], (20, n, 2, 1)
    )
    direction = unit(direction)
    diff = truth - np.roll(truth, 1, axis=0)
    y = np.sum(direction * truth[:, :, None, :], -1)
    y[:, :, 2] = (direction[:, :, 2] * diff).sum(-1)
    y[:, :, :2] += r.normal(0, drift, (20, 8))[:, group, None]
    sigma = np.array([noise, noise, jitter]) * r.uniform(0.73, 1.27, y.shape)
    y += sigma * r.normal(size=y.shape)
    y += (r.random(y.shape) < bad) * r.normal(0, 1.28, y.shape)
    missing = r.random(y.shape) < 0.13
    cone = q @ unit(r.normal(size=3)) > np.cos(hole)
    start = r.integers(3, 12)
    missing[start : start + 7, cone, :] = True
    missing[0, :, :2] = True
    sigma[missing] = 0
    y[missing] = 0
    case = dict(
        points=points,
        spacing=spacing,
        faces=f,
        atlas=atlas,
        mean=mean,
        std=std,
        group=group,
        direction=direction,
        y=y,
        sigma=sigma,
    )
    return case, x + truth

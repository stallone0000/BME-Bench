"""Downsampled geometric photon fields. Distances in mm, doses in Gy."""

import numpy as np

# Site, target axes, OAR orientation and separation, beam fan distortion,
# attenuation, penumbra, scatter strength, longitudinal shear.
REGIMES = [
    (7, (24, 20, 19), 0.1, 7, 0.06, 0.004, 0.43, 0.006, 0.0),
    (9, (20, 22, 17), 0.9, 5, 0.20, 0.005, 0.44, 0.005, 0.1),
    (7, (29, 18, 18), 1.8, 4, 0.10, 0.003, 0.46, 0.007, 0.2),
    (9, (19, 24, 18), 2.6, 3, 0.32, 0.006, 0.41, 0.006, -0.2),
    (7, (23, 19, 22), 3.2, 6, 0.27, 0.004, 0.45, 0.008, -0.1),
    (9, (22, 20, 16), 4.3, 4, 0.17, 0.007, 0.42, 0.006, 0.3),
    (7, (26, 21, 16), 5.2, 3, 0.34, 0.003, 0.43, 0.008, -0.3),
    (9, (18, 23, 20), 5.9, 6, 0.25, 0.006, 0.46, 0.007, 0.2),
    (7, (21, 24, 20), 2.2, 4, 0.15, 0.005, 0.42, 0.006, 0.3),
    (9, (23, 17, 18), 3.7, 3, 0.28, 0.005, 0.45, 0.008, -0.3),
    (7, (25, 21, 19), 4.9, 5, 0.33, 0.004, 0.44, 0.005, 0.2),
    (9, (21, 22, 19), 1.4, 4, 0.12, 0.007, 0.43, 0.007, -0.1),
]


def phantom(i, seed):
    rng = np.random.default_rng([seed, i])
    b, radii, ang, gap, warp, mu, sigma, tail, tilt = REGIMES[i]
    rx, f = (60.0, 30) if b == 7 else (25.0, 5)
    ang += rng.uniform(-0.09, 0.09)
    radii = np.array(radii) * rng.uniform(0.98, 1.02, 3)
    normal = np.array([np.cos(ang), np.sin(ang), 0])
    tangent = np.cross([0.0, 0.0, 1.0], normal)
    center = normal * rng.uniform(13, 21)

    def ball(n):
        pts = rng.normal(size=(n, 3))
        return pts * (rng.random((n, 1)) ** (1 / 3) / np.linalg.norm(pts, axis=1)[:, None])

    def untwist(p):
        q = p.copy()
        q[:, 0] -= tilt * q[:, 2]
        return q

    def target(n):
        p = ball(n) * radii
        p[:, 0] += tilt * p[:, 2]
        return p

    def organ(n, vec, side, axes):
        frame = np.stack([vec, side, [0, 0, 1.0]])
        offset = vec * (np.linalg.norm(radii * vec) + axes[0] + gap)
        points = (ball(n * 2) * axes) @ frame + offset
        return points, lambda p: np.linalg.norm((p - offset) @ frame.T / axes, axis=1) > 1

    def outside(p):
        return np.linalg.norm(untwist(p) / radii, axis=1) > 1

    pt = target(240)
    o1, ext1 = organ(230, normal, tangent, (14, 24, 28))
    o2, ext2 = organ(250, -tangent, normal, (19, 21, 29))
    tissue = ball(1250) * [105, 88, 52] - center
    xyz = np.vstack(
        (
            pt,
            o1[outside(o1)][:230],
            o2[outside(o2) & ext1(o2)][:250],
            tissue[outside(tissue) & ext1(tissue) & ext2(tissue)][:880],
        )
    )
    region = np.repeat(np.arange(4), [240, 230, 250, 880])
    cc = rng.uniform(0.75, 1.25, len(region)) * np.array([0.17, 0.18, 0.21, 1.9])[region]
    shape = (b, 5, 7)
    v, u = np.mgrid[-2:3, -3:4].reshape(2, -1) * 12.0
    theta = np.arange(b) * 2 * np.pi / b + 0.12 * i + rng.uniform(-0.04, 0.04, b)
    theta += warp * np.sin(2 * theta + 0.3)
    panels = []
    for j, t in enumerate(theta):
        d = np.array([np.cos(t), np.sin(t), 0])
        e = np.cross([0.0, 0.0, 1.0], d)
        depth = (xyz @ d)[:, None]
        lateral = (xyz @ e)[:, None]
        z = xyz[:, 2, None]
        mag = (1000 + depth) / 1000
        density = (
            1 - 0.32 * np.tanh((xyz @ normal)[:, None] / 28)
            if b == 7
            else 1 + 0.15 * np.cos(z / 12)
        )
        attenuation = np.exp(-mu * (depth + center @ d) * density) / mag**2
        # Field-specific isocenter drift and off-axis attenuation.
        shift = 1.6 * np.sin(2 * t + ang) * (1.0 if b == 7 else 0.55)
        attenuation *= 1 - 0.14 * np.exp(-(((lateral - 22 * np.sin(ang)) / 20) ** 2)) * (depth > 8)
        dx = lateral / mag - u - shift
        dy = z / mag - v + 0.6 * shift
        width = sigma * 12 * (1 + 0.0008 * depth + 0.03 * np.sin(t))
        core = np.exp(-0.5 * ((dx / width) ** 2 + (dy / (width * 0.95)) ** 2))
        halo = np.exp(-0.5 * ((dx / 38) ** 2 + (dy / 32) ** 2))
        wide = np.exp(-0.5 * ((dx / 90) ** 2 + (dy / 85) ** 2))
        scatter = (
            tail
            * (0.8 * halo + 0.43 * wide)
            * (1 + 0.21 * np.cos(2 * t + z / 20) + 0.08 * np.sin(u / 17 + t))
        )
        panels.append((core + scatter) * attenuation * (1 + 0.07 * np.cos(t + u / 25)))
    A = np.hstack(panels)
    c = dict(
        region=region,
        xyz=xyz,
        cc=cc,
        shape=shape,
        rx=rx,
        fractions=f,
        max_gy=rx * np.array([1.12, 0.82, 0.85, 1.22]),
        mean_gy=rx * np.array([0.27, 0.275]),
        cap=rx / f * 3.4 / b,
        rank=8,
        threshold_perc=float(3.3 / A.max()),
    )
    return c, A

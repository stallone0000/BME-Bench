"""Bilateral evoked-response phantoms in mm, nA m, microvolts."""

from types import SimpleNamespace
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.linalg import block_diag
from noise import expand_topomap

# contacts, SNR dB (whole recording), satellites, spread mm, delay,
# electrode pops, head error mm, noise colour, focus bias
REGIMES = [
    (56, 6, 2, 15, 0.16, 2, 1.0, 0.10, "all"),
    (48, 4, 2, 12, 0.22, 3, 1.2, 0.18, "deep"),
    (56, 5, 3, 19, 0.21, 3, 1.0, 0.17, "bilateral"),
    (40, 5, 2, 17, 0.25, 2, 1.4, 0.20, "all"),
    (48, 3, 2, 15, 0.17, 4, 0.9, 0.25, "all"),
    (56, 4, 2, 18, 0.28, 2, 1.3, 0.15, "deep"),
    (48, 6, 3, 13, 0.19, 3, 1.5, 0.14, "bilateral"),
    (56, 4, 2, 16, 0.27, 5, 0.8, 0.16, "all"),
    (48, 5, 2, 21, 0.21, 2, 1.6, 0.22, "all"),
    (56, 3, 3, 16, 0.20, 3, 1.1, 0.23, "bilateral"),
    (48, 5, 2, 14, 0.28, 3, 1.2, 0.21, "inferior"),
    (56, 4, 3, 17, 0.24, 4, 1.3, 0.19, "all"),
]
V, M, T = 96, 72, 80


def sphere(n, rng, floor=-1):
    k = np.arange(n) + 0.5
    z = 1 - (1 - floor) * k / n
    p = k * 2.39996323 + rng.uniform(0, 6.28)
    return np.column_stack(
        [np.cos(p) * np.sqrt(1 - z * z), np.sin(p) * np.sqrt(1 - z * z), z]
    )


def cortex(side, rng):
    unit = sphere(V, rng)
    tri = ConvexHull(unit).simplices
    radius = np.array([31, 68, 57]) * rng.uniform(0.96, 1.04, 3)
    wave = np.sin(9 * unit[:, 1] + rng.uniform(-3, 3)) * np.cos(7 * unit[:, 2])
    pos = unit * (1 + 0.098 * wave[:, None] + rng.normal(0, 0.024, (V, 1))) * radius + [
        side * 36,
        0,
        3,
    ]
    # Cotangent stiffness with uniform lumped mass on quasi-uniform samples.
    L = np.zeros((V, V))
    normal = np.zeros_like(pos)
    area = 0.0
    for i, j, k in (np.roll(tri, s, axis=1).T for s in range(3)):
        a, b = pos[j] - pos[i], pos[k] - pos[i]
        n = np.cross(a, b)
        length = np.linalg.norm(n, axis=1)
        area += length.sum() / 6
        w = 0.5 * (a * b).sum(1) / length
        np.add.at(L, (j, k), -w)
        np.add.at(L, (k, j), -w)
        np.add.at(normal, i, n * np.sign((n * unit[i]).sum(1))[:, None])
    L -= np.diag(L.sum(1))
    vals, U = np.linalg.eigh(L * (V / area))
    vals[0] = 0
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return pos, normal, vals[:M], U[:, :M]


def epoch(rng, reg):
    c, snr, count, width, speed, pops, error, colour, bias = REGIMES[reg]
    xyz, normals, vals, modes = map(np.array, zip(cortex(-1, rng), cortex(1, rng)))
    xyz = xyz.reshape(-1, 3)
    normals = normals.reshape(-1, 3)
    A = block_diag(*modes)
    cap = sphere(c, rng, -0.69) * [90, 99, 93]

    def forward(el):
        d = el[:, None, :] - xyz
        g = (
            (d * normals).sum(2)
            / (4 * np.pi * 0.30 * np.linalg.norm(d, axis=2) ** 3)
            * 1000
        )
        return g - g.mean(0)

    K = forward(cap)
    actual = forward(cap + rng.normal(0, error, cap.shape))
    t = np.arange(T)
    x = np.zeros((2 * V, T))
    first = None
    for k in range(count + 1):
        space = np.arange(2 * V)
        if k == 0:
            if bias == "deep":
                space = space[np.linalg.norm(xyz, axis=1) < 49]
            if bias == "inferior":
                space = space[xyz[:, 2] < -18]
        else:
            space = space[np.linalg.norm(xyz - xyz[first], axis=1) > 38]
            if k == 1 and bias == "bilateral":
                space = space[space // V != first // V]
        center = rng.choice(space)
        if first is None:
            first = center
        r = width * rng.uniform(0.82, 1.21)
        patch = A @ (A[center] * np.exp(-0.5 * r * r * vals.ravel()))
        patch /= patch.max()
        d = xyz - xyz[center]
        vec = rng.normal(size=3)
        delay = d @ vec / np.linalg.norm(vec) * speed
        delay = np.clip(delay, -8, 8)
        onset = rng.uniform(14, 22) + k * rng.uniform(9, 15)
        tau = rng.uniform(3.4, 5.6)
        u = (t - onset - delay[:, None]) / tau
        pulse = np.exp(-0.5 * u * u) - rng.uniform(0.38, 0.82) * np.exp(
            -0.25 * (u - 2.8) ** 2
        )
        amp = 12 * rng.choice([-1, 1]) * (1 if k == 0 else rng.uniform(0.51, 0.91))
        x += amp * patch[:, None] * pulse
    x = A @ (A.T @ x)
    cov = np.exp(-(cdist(cap, cap) ** 2) / 3200) + np.diag(rng.uniform(0.35, 1.15, c))
    P = np.eye(c) - 1 / c
    y = expand_topomap(actual, x, snr, 2 * T, SimpleNamespace(data=P @ cov @ P))[0]
    rms = y[:, :T].std()
    # Smooth nonstationary background, common drift and intermittent contact faults.
    z = np.arange(2 * T)
    for _ in range(4):
        wave = np.sin(rng.uniform(0.06, 0.39) * z + rng.uniform(0, 6)) * (
            0.4 + z / (2 * T)
        )
        y += colour * rms * rng.normal(size=(c, 1)) * wave
    y += rms * rng.normal(size=(c, 1)) * np.linspace(-0.26, 0.26, 2 * T)
    for ch in rng.choice(c, pops, replace=False):
        j = rng.integers(T - 5, 2 * T)
        y[ch] += (
            rng.choice([-1, 1])
            * rng.uniform(9, 26)
            * rms
            * np.exp(-0.5 * ((z - j) / rng.uniform(0.55, 2.3)) ** 2)
        )
    return (P @ y, K, xyz, vals, modes), x

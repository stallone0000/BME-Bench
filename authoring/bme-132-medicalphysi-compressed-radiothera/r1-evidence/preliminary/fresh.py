"""Sampled photon influence on material voxels and a sequence of field registrations."""

import numpy as np
from scipy.stats import qmc

SEED = 1551497281


def cloud(rng, count):
    sample = qmc.Sobol(3, seed=int(rng.integers(2**31))).random_base2(10)[:count]
    r, z, az = sample.T
    z = 2 * z - 1
    rho = np.sqrt(1 - z * z)
    return np.stack(
        [rho * np.cos(2 * np.pi * az), rho * np.sin(2 * np.pi * az), z], 1
    ), r[:, None]


def generate(i):
    family, side = divmod(i, 2)
    rng = np.random.default_rng([SEED, i])
    b, h, w = [(5, 5, 5), (5, 6, 5), (5, 5, 6), (5, 4, 6), (5, 5, 5), (6, 5, 5)][family]
    counts = [256, 128, 128, 512]
    labels = np.repeat(np.arange(4), counts)
    centers = [[0, 0, 0], [4, 3, 16] if family == 1 else [20, 4, 3], [-6, -21, -3]]
    axes = [[10, 8, 5.8] if family == 3 else [9, 8, 7], [6, 7, 6], [8, 6, 8]]
    xyz = []
    for k in range(3):
        direction, radius = cloud(rng, counts[k])
        xyz.append(
            direction * radius ** (1 / 3) * axes[k]
            + centers[k]
            + rng.uniform(-0.24, 0.24, 3)
        )
    direction, radius = cloud(rng, counts[3])
    xyz.append(direction * (16 + 13 * radius) * [1, 1, 0.47])
    perm = rng.permutation(len(labels))
    xyz, labels = np.vstack(xyz)[perm], labels[perm]
    cc = 0.12 * rng.lognormal(0, 0.53 if family == 4 else 0.25, len(labels))
    F = 5
    u = 2.35 + 0.18 * side
    R = F * u
    Y, X = np.indices((h, w)).reshape(2, -1)
    Y, X = (Y - (h - 1) / 2) * 5, (X - (w - 1) / 2) * 5
    blocks = []
    view = []
    for j in range(b):
        angle = np.pi * (j + 0.22 * side) / b + rng.uniform(-0.025, 0.025)
        tilt = (0.41 if family == 2 else 0.1) * np.cos(j * 2.1)
        axis = np.array([np.cos(angle), np.sin(angle), 0])
        ray = np.array([-axis[1] * np.cos(tilt), axis[0] * np.cos(tilt), np.sin(tilt)])
        view.append([np.cross(axis, ray), axis])
        y, x, z = np.stack([*view[-1], ray]) @ xyz.T
        r2 = (x[:, None] - X) ** 2 + (y[:, None] - Y) ** 2
        sigma = 3.25 + 0.14 * np.sin(j + i)
        core = np.exp(-0.5 * r2 / sigma**2)
        scatter = 0.006 * np.exp(-r2 / 620) + 0.0014
        blocks.append(
            (core + scatter)
            * np.exp(-0.004 * z[:, None])
            * rng.uniform(0.94, 1.06, len(X))
        )
    A = np.hstack(blocks) * (2.35 / b)
    # Commissioned scan slots. Early field closures differ from the late time squeeze.
    windows = np.array([0.285, 0.28, 0.277, 0.145, 0.119])[:, None] * np.ones((F, b))
    for t in range(F):
        windows[t, (family + side + 2 * t) % b] *= 0.42
        windows[t, (family + side + 2 * t + 2) % b] *= 0.78
    case = dict(
        shape=(b, h, w),
        region=labels,
        xyz=xyz,
        cc=cc,
        fractions=F,
        rx=R,
        cap=0.46 * u,
        max_gy=R * np.array([1.14, 0.94, 0.94, 1.12]),
        mean_gy=R * np.array([0.38, 0.35]),
        rank=8,
        threshold_perc=3.55,
        windows=windows,
        ab=np.array([3.0, 2.5]),
        hot=np.array([0.49, 0.40]),
    )
    return case, A, np.array(view)


def observe(i, t, c, view):
    # The current observation is generated on demand, outside the workers.
    rng = np.random.default_rng([SEED, i, t, 897])
    family, side = divmod(i, 2)
    b, h, w = c["shape"]
    drift = np.array(
        [
            [1, 0.3, 0.2],
            [0.1, 0.4, 1.1],
            [0.8, -0.8, 0.4],
            [0.2, -0.4, 0.95],
            [-0.4, 0.9, -0.5],
            [0.65, 0.4, -0.65],
        ]
    )[family]
    delta = drift * [0.25, -1.25, -0.95, 1.45, 0.6][t] * (-1) ** side
    offset = view @ (delta + rng.uniform(-0.26, 0.26, 3)) / 5
    gain = rng.uniform(0.965, 1.035, b)
    gain[(family + side + 3 * t + 1) % b] *= [0.91, 0.77, 1.09, 0.84, 0.92][t]
    T = np.zeros((b * h * w, b * h * w))
    for j, (dy, dx) in enumerate(offset):
        row, col = np.indices((h, w)).reshape(2, -1)
        source = (j * h + row) * w + col
        for sy, wy in [(0, 1 - abs(dy)), (int(np.sign(dy)), abs(dy))]:
            for sx, wx in [(0, 1 - abs(dx)), (int(np.sign(dx)), abs(dx))]:
                dest = (j * h + (row + sy).clip(0, h - 1)) * w + (col + sx).clip(
                    0, w - 1
                )
                T[dest, source] += gain[j] * wy * wx
    return T

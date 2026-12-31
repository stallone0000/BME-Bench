"""Paired centerline CTPA phantom. No patient data."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# live blood HU above clot, attenuation noise, rim noise, mixing frequency,
# max smear width, edge involvement, baseline variation, motion propensity
PROFILES = [
    (340, 15, .028, .21, .95, .26, .025, .38),
    (215, 17, .030, .25, 1.1, .31, .032, .45),
    (315, 21, .035, .32, 1.2, .24, .035, .85),
    (330, 15, .030, .56, 1.0, .27, .030, .62),
    (295, 16, .032, .32, 1.55, .35, .030, .70),
    (310, 18, .041, .31, 1.1, .19, .038, .85),
    (280, 17, .034, .29, 1.1, .43, .040, .58),
    (320, 16, .035, .34, 1.2, .30, .068, .68),
    (255, 17, .036, .40, 1.3, .28, .046, .85),
    (305, 23, .031, .25, 1.1, .35, .030, .55),
    (335, 17, .033, .41, 1.2, .29, .033, .66),
    (285, 18, .036, .38, 1.3, .32, .045, .75),
]


def groups(level, parent):
    return np.where(level <= 2, -1, np.where(level == 3, np.arange(len(level)), parent))


def generate(rng, regime):
    B, N, R, A, P, L, drift, motion = PROFILES[regime]
    counts = np.array([3, 2, 5, 5, 5]) + rng.integers(-1, 2, 5)
    parent = np.r_[-1, 0, 0, 1, 1, 1, 2, 2, np.repeat(np.arange(3, 8), counts)]
    n = len(parent)
    level = np.repeat([1, 2, 3, 4], [1, 2, 5, n-8])
    g = groups(level, parent)
    ids = np.unique(g, return_inverse=True)[1]
    d = rng.integers(1, 4, 6) * rng.choice([-1, 1], 6) * (rng.random(6) < motion)
    shift = d[ids]
    u = rng.uniform
    z = rng.standard_normal
    t = np.arange(40)[None, :] - 4
    spacing = u(.6, 1.2, n)
    rad0 = np.take([0, 12., 8., 4.6, 2.55], level)[:, None] * u(.85, 1.15, (n, 1))
    ripple = gaussian_filter1d(z((n, 40)), 1.1, axis=-1)
    lumen = rad0 * (1 + .068*ripple - .004*(t-15))
    radius = np.stack([lumen, sample(lumen, shift)], axis=1)
    radius[:, 1] *= u(.95, 1.05, (n, 1))
    radius[:, 1] += rad0 * R * (1.4*z((n, 40)) + 2.4*gaussian_filter1d(z((n,40)), 1., axis=1))

    # Local cast morphology, variable shoulder steepness
    prob = np.full(n, L)
    if regime == 9:
        prob[:8] *= 1.6
    if regime == 10:
        prob[:8] *= .45
    active = rng.random(n) < prob
    if active.sum() < 2:
        active[rng.choice(n, 2, replace=False)] = True
    width = u(2, 7.7, (n, 1))
    if regime in (5, 10):
        width *= .75
    c = u(width, 31-width)
    taper = u(.24, 1.25, (n, 1))
    x = np.abs((t-c)/width)
    shape = np.clip((1-x)/taper, 0, 1)
    peak = u(.16, 1.06, (n, 1)).clip(max=1)
    if regime == 11:
        peak = rng.choice([.25, .5, .75], (n, 1)) + u(-.105, .105, (n, 1))
    f = active[:, None] * shape / shape.max(1, keepdims=True) * peak

    pool = u(.9, 1.1, 2) * B * [1., .8]
    transit = pool * (z((6, 2))[ids]*.055 - level[:, None]*.046)
    # Offset of the heart-pool ROI versus pulmonary bolus, shared across branches.
    bias = transit.mean(0)
    transit -= transit.mean(0)
    blood = pool + transit
    pool = pool - bias
    transit += bias/(n+1)
    psf = u(.72, 1.14, 2)*P
    noise = .76 * N * u(.85, 1.15, 2)
    images = []
    for k in range(2):
        attenuation = 1 + np.clip(drift*(.8*z((6, 1))[ids] + .55*z((n, 1))), -.18, .18)
        attenuation = attenuation + drift*z((n, 1))*(t-16)/32
        # Contrast mixing in one acquisition can mimic a real cast.
        a = (rng.random((n, 1)) < (A if k==0 else np.where(a > 0, .08*A, A)))*u(.17, .79, (n, 1))
        mix = a * np.clip((1-abs(t-u(2, 29, (n, 1)))/u(2, 8, (n, 1)))/u(.55, 1.2, (n, 1)), 0, 1)
        y = gaussian_filter1d(attenuation * (1-f)*(1-mix), psf[k], axis=1, mode="nearest")
        if k:
            y = sample(y, shift)
        y = 45 + blood[:, k, None]*y + noise[k]*z(y.shape)
        # sparse streaks and reconstructed gaps
        y += (rng.random(y.shape) < .008)*z(y.shape)*85
        y[rng.random(y.shape) < (.052 if regime in (2, 8) else .015)] = np.nan
        images.append(y)
    order = rng.permutation(n)
    parent = np.where(parent < 0, -1, np.argsort(order)[parent])
    raw = dict(parent=parent[order], level=level[order], radius=radius[order],
               hu=np.stack(images, axis=1)[order], spacing=spacing[order],
               pool=pool, transit=transit[order], noise=noise, psf=psf)
    return raw, shift[order], f[order, 4:36]


def sample(y, offset):
    return np.take_along_axis(y, (np.arange(40)-offset[:, None]).clip(0, 39), axis=1)

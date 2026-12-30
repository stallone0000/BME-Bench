import numpy as np

# Duration, diploid sizes, directional rates in units of 1e-5
families = [
    (
        "crash",
        (6, 6),
        16,
        [
            [250, 6000, 950, 4500, 3100, 3, 4, 13, 18],
            [310, 950, 1750, 3100, 4000, 12, 16, 22, 9],
            [280, 6000, 9200, 4000, 6600, 4, 8, 5, 7],
        ],
    ),
    (
        "reversal",
        (7, 5),
        15,
        [
            [310, 3900, 5000, 4100, 4200, 49, 34, 1, 2],
            [240, 5100, 4500, 3800, 2800, 1, 2, 48, 42],
            [290, 4600, 2900, 2900, 4700, 50, 33, 2, 1],
        ],
    ),
    (
        "founder",
        (4, 8),
        15,
        [
            [430, 13000, 4200, 16000, 1800, 3, 23, 23, 2],
            [180, 3900, 4200, 980, 1220, 5, 4, 3, 4],
            [220, 11000, 9500, 4600, 8200, 1, 3, 14, 23],
        ],
    ),
    (
        "contact",
        (6, 7),
        18,
        [
            [140, 5000, 4400, 3900, 2400, 26, 40, 38, 10],
            [220, 12000, 7200, 8000, 7500, 0.2, 0.4, 0.2, 0.3],
            [120, 1700, 1200, 2000, 2700, 11, 25, 35, 12],
            [230, 5500, 7100, 6000, 4300, 0.3, 0.6, 0.2, 0.4],
            [100, 4500, 4000, 3300, 2700, 15, 20, 21, 34],
        ],
    ),
]


def cases(seed):
    rng = np.random.default_rng(seed)
    for name, ns, r, sched in families:
        for i, stretch in enumerate([0.94, 1.05, 1.16]):
            e = np.array(sched, dtype=float)
            e[:, 5:] *= 1e-5
            e[:, 0] *= stretch * 1.8
            # Vary epoch lengths and slopes while keeping integrated exposures close.
            clock = np.exp(rng.uniform(-0.065, 0.065, (len(e), 1)))
            e[:, :5] *= clock
            e[:, 5:] /= clock
            tilt = rng.uniform(-0.07, 0.07, (len(e), 4))
            e[:, 1::2] *= np.exp(tilt)
            e[:, 2::2] *= np.exp(-tilt)
            assert e[:, 0].max() <= 1100 and e[:, 0].sum() <= 3000
            assert e[:, 1:5].min() >= 800 and e[:, 1:5].max() <= 20000
            assert e[:, 5:].min() >= 1e-6 and e[:, 5:].max() <= 6e-4
            d = np.prod(np.add(ns, 1)) - 2
            p = rng.random((d, [1, 6, 12][i]))
            if i == 1:
                p[:, 0] = 1
            if i == 2:
                p = (p > 0.85).astype(float)
            yield name, ns, r, e, p

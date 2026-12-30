import numpy as np
from scipy.fft import idct
from device import field

# Counts by type, depth, band centre and half-width (Hz), background,
# contamination probability, maximal echo, number of refinements.
PROFILES = [
    (32,16,16,.063,10, 5,.13,.24,.31,1290),
    (16,24,24,.056,18, 7,.14,.26,.38,1330),
    (24,24,16,.070,32, 9,.11,.22,.43,1350),
    (32,20,12,.058, 7, 4,.15,.30,.35,1230),
    (16,16,32,.063,40, 8,.10,.24,.42,1410),
    (28,12,24,.071,24,10,.12,.28,.32,1370),
    (20,32,12,.055,12, 6,.16,.25,.38,1300),
    (24,12,28,.066,16, 8,.14,.30,.40,1320),
    (20,24,20,.068,35,11,.12,.24,.39,1420),
    (36,16,12,.056,20, 6,.16,.27,.37,1270),
    (12,28,24,.061,28, 8,.13,.29,.44,1390),
    (24,20,20,.064, 9, 5,.14,.32,.35,1260),
    (28,20,16,.066,26,10,.13,.30,.36,1380),
]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cap(n, rng):
    h = np.linspace(-.26, .98, n)
    a = 2.39996323 * np.arange(n) + rng.uniform(0, 6.28)
    r = np.sqrt(1-h*h)
    return np.stack([r*np.cos(a), r*np.sin(a), h], -1)


def calibrate(rng, counts, depth):
    kind = np.repeat(np.arange(3), counts)
    normals = np.concatenate([cap(n, rng) for n in counts])
    pos = normals * np.where(kind == 0, .092, .108)[:, None]
    axis = unit(normals + rng.normal(0, .15, normals.shape))
    src = cap(16, rng)
    moment = unit(np.cross(src, rng.normal(size=src.shape)) + .37*src)
    delta = pos[:, None] - depth * src

    def magnetic(d):
        return (np.cross(moment, d) * axis[:, None]).sum(-1) / np.linalg.norm(d, axis=-1)**3

    raw = magnetic(delta)
    raw[kind == 1] -= magnetic(delta + .017*axis[:, None])[kind == 1]
    raw[kind == 0] = ((moment * delta).sum(-1) /
                      np.linalg.norm(delta, axis=-1)**3)[kind == 0]
    for k in range(3):
        sub = raw[kind == k]
        raw[kind == k] = (sub - sub.mean(0)) / (4*sub.std())
    raw /= np.linalg.norm(raw, axis=0) / 2
    # Signed field as the difference of two distributions with a balancing anchor.
    balanced = np.c_[raw, -raw.sum(1)]
    pair = np.maximum(np.c_[balanced, -balanced], 0) + .01
    gain = pair[:, :17].sum(1)
    query = np.sqrt(17)*np.log(pair / gain[:, None])
    return kind, query, gain


def epoch(rng, profile):
    a,b,c,depth,mu,width,noise,prob,echo,budget = profile
    C, T = a+b+c, 512
    kind, query, gain = calibrate(rng, [a,b,c], depth)
    L = field(query, gain)
    centres = np.maximum(5, rng.normal(mu, 4, (16,1)))
    f = np.arange(T)/4
    spec = np.maximum(0, 1-((f-centres)/width)**2)
    spec[:, :2] = 0
    psd = spec * (T / spec.sum(1, keepdims=True))
    j = idct(rng.normal(size=psd.shape)*np.sqrt(psd), norm='ortho')
    y = L @ j
    lag = rng.integers(1, 5, C)
    tap = rng.uniform(.08, echo, C)
    shifted = np.maximum(0, np.arange(T) - lag[:, None])
    x = (1-tap[:,None])*y + tap[:,None]*np.take_along_axis(y, shifted, 1)
    ref = rng.normal(size=(3,T))
    ref = np.cumsum(ref, axis=1)/24 + .3*ref
    x += ref[kind]
    sigma = noise*rng.uniform(.65, 1.35, C)
    bad = rng.random((C,T//16)) < prob
    burst = bad*rng.uniform(.7, 1.6, bad.shape)
    x += rng.normal(size=x.shape)*np.hypot(sigma[:,None], burst.repeat(16, 1))
    valid = (rng.random((C,T//16)) > .11).repeat(16,1)
    valid[rng.choice(C,C//4,replace=False)] = False
    x[~valid] = 0.
    assert (~valid.any(1)).sum() == 16
    assert bad[valid[:, ::16]].mean() < .5
    return dict(x=x, valid=valid, query=query, gain=gain, kind=kind, sigma=sigma,
                tap=tap, lag=lag, psd=psd, budget=np.array(budget)), j

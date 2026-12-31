def protocol(split_method):
    if str(split_method).endswith("1"):
        return [
            -50, -10, -8, -4.5, -4, -3.5, -3, -2.5, -1, -0.5, 0,
            0.5, 1, 2.5, 3, 3.5, 4, 4.5, 8, 10, 50,
        ]
    if str(split_method).endswith("2"):
        return [
            -50, -20, -10, -8, -6, -5, -4.5, -4, -3.5, -3, -2.5, -1.5, -1, -0.5, 0,
            0.5, 1, 1.5, 2.5, 3, 3.5, 4, 4.5, 5, 6, 8, 10, 20, 50,
        ]
    if str(split_method).endswith("3"):
        return [
            -50, -35, -25, -20, -14, -10, -9, -8, -7, -6, -5, -4.5, -4, -3.5, -3,
            -2.5, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8,
            9, 10, 14, 20, 25, 35, 50,
        ]


import numpy as np
from scipy.ndimage import gaussian_filter, shift

DENSE = np.r_[-50., -35, -25, -20, -17, -14, -12, -11, np.arange(-10, 10.25, .25),
              11, 12, 14, 17, 20, 25, 35, 50]

# count pattern, noise SD, displacement scale, missing fraction, ghost strength,
# field strength, spatial tissue scale, focal load, motion mode
REGIMES = [
    (1,.005, .65,.03,.03,.14, 3.2, 3,0),
    (2,.007,1.30,.04,.05,.18, 2.0, 4,1),
    (3,.009,1.65,.08,.07,.21, 2.6, 3,2),
    (1,.007,1.40,.06,.06,.19, 1.9, 4,2),
    (2,.005,1.65,.13,.04,.23, 3.3, 2,0),
    (3,.006,1.20,.15,.08,.16, 1.8, 6,1),
    (1,.006,1.60,.09,.08,.23, 2.4, 3,1),
    (2,.009, .80,.05,.03,.14, 1.6, 6,2),
    (3,.008,1.70,.04,.06,.25, 3.8, 2,0),
    (1,.008,1.10,.08,.05,.17, 3.5, 5,0),
    (2,.006,1.45,.12,.07,.24, 2.2, 5,2),
    (3,.007, .95,.10,.06,.22, 1.7, 4,1),
]


def truth_z(p, ppm, cal):
    # Independent of candidate renderer, channel by channel.
    d = ppm[:, None, None] - p[..., 4]
    z = 1 - p[..., 0] / (1 + (2*d / p[..., 5])**2)
    for k, (mu, width) in enumerate(cal, 1):
        z -= p[..., k] / (1 + (2*(d-mu)/width)**2)
    return z


def case(seed, i, j):
    rng = np.random.default_rng([seed, i, j])
    pat, sd, distance, holes, ghost, field, scale, load, mode = REGIMES[i]
    f = np.asarray(protocol(pat), float)
    n = len(f)
    h, w = (44, 48) if j % 2 == 0 else (48, 46)
    y, x = np.mgrid[:h, :w]
    y, x = (y-(h-1)/2)/(h*.427), (x-(w-1)/2)/(w*.395)

    def smooth(s):
        a = gaussian_filter(rng.normal(size=x.shape), s)
        return np.tanh((a-a.mean())/a.std())

    r = np.hypot(x, y) + .033*smooth(2.4)
    mask = r < 1
    wm = np.tanh(4*(.76-r+.19*smooth(scale))/.28)*.5+.5
    csf = ((np.abs(x) - .136 + .035*smooth(2.2))**2/.062**2 +
           (y+.03)**2/.235**2 < 1).astype(float)
    csf = gaussian_filter(csf, .39)
    lesion = np.zeros_like(x)
    for _ in range(load):
        ang, rad = rng.uniform(0, 6.28), rng.uniform(.27, .81)
        dist = np.hypot(x-rad*np.cos(ang), y-rad*np.sin(ang))
        lesion = np.maximum(lesion, np.clip((rng.uniform(.09,.22)-dist)*25+.5,0,1))
    m0 = (1-.16*wm+.17*csf+.075*lesion+.055*smooth(1.)+.09*smooth(8))*mask
    water = .666-.067*wm+.093*csf-.033*lesion+.021*smooth(2)
    apt = .036-.012*wm+.033*lesion-.014*csf+.006*smooth(2.4)
    noe = .044+.022*wm-.023*lesion-.031*csf+.008*smooth(2)
    mt = .096+.059*wm-.047*lesion-.079*csf+.012*smooth(3)
    b0 = field*(.72*smooth(7)+.23*smooth(3)+.16*x)
    width = 1.29+.33*wm-.20*csf+.09*lesion+.08*smooth(4)
    p = np.stack([water, apt, noe, mt, b0, width], -1)
    p[...,1:4] = np.maximum(p[...,1:4], .003)
    p[...,5] = np.clip(width, 1, 2)
    cal = np.array([[3.5,3.5],[-3.5,4.5],[-1.,27.5]]) + rng.uniform(-1,1,(3,2))*[.14,.35]
    cal[2,1] += rng.uniform(-1.8,1.8)
    z = truth_z(p, f, cal)
    poses = rng.uniform(-1,1,(n,2))
    if mode == 0:
        poses = .36*poses + .64*np.sin(np.arange(n)[:,None]*[.6,.43]+rng.uniform(0,6,2))
    if mode == 1:
        poses = .25*poses + .75*np.repeat(rng.choice([-1,1],((n+3)//4,2)),4,0)[:n]
    poses *= distance
    nav = poses + rng.uniform(-.32,.32,poses.shape)
    clean = np.stack([shift(a*m0, b, order=1, mode='nearest') for a,b in zip(z, poses)])
    raw = clean + rng.normal(size=z.shape)*sd
    for k in rng.choice(n, n//4, replace=False):
        raw[k] += ghost*rng.choice([-1,1])*np.roll(clean[k], h//3, axis=0)
    valid = rng.random(z.shape) >= holes
    for k in rng.choice(n, n//5, replace=False):
        row = rng.integers(h-5)
        valid[k,row:row+4] = False
    raw[~valid] = 0.
    return (raw,valid,m0,f,nav,cal,float(sd)), (p,poses,clean)

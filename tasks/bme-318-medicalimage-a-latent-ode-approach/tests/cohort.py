import numpy as np
from modules import N, R, A, MEAN, SCALE, anatomy, sample, dynamics, decode, topology

# rate, frames, slice timing, respiratory excursion, rotation, noise,
# contour bias, missing wedge, bad sectors, LV/RV deficit, delayed filling
REGIMES = [
    (51, 15, .85, 1.4, .8, .52, .37, 3, .15, 0, 0, 1),
    (112, 11, .85, .7, 1., .55, .48, 4, .12, 0, 1, 0),
    (83, 12, 1.3, .8, .9, .5, .37, 3, .21, 0, 0, 0),
    (72, 14, 1., 1.7, 1.3, .46, .39, 3, .13, 1, 0, 0),
    (66, 13, 1., 1., .6, .62, .59, 3, .14, 0, 0, 0),
    (98, 12, .95, 1., .75, .57, .41, 5, .18, 0, 1, 1),
    (58, 14, 1.1, .9, 1., .51, .41, 4, .24, 1, 0, 1),
    (87, 13, .85, 1., 1.5, .55, .46, 3, .19, 0, 0, 0),
    (76, 11, 1.12, .85, 1., .57, .38, 4, .18, 1, 1, 0),
    (103, 13, .88, 1.15, .95, .49, .6, 4, .18, 0, 0, 1),
    (62, 12, 1.12, 1., 1.2, .58, .43, 3, .2, 0, 1, 0),
    (92, 14, 1.2, 1.2, .8, .6, .45, 4, .15, 1, 0, 1),
]
COUNT = 30
GRID = np.arange(32)/32
FACES = topology()


def volume(x):
    a, b, c = (x[:, :, ids] for ids in FACES.T)
    return (a*np.cross(b, c)).sum(axis=(-1, -2))/6000


def valid(x):
    v = volume(x)
    ef = 1-v.min(0)/v[0]
    if np.any((ef < .10) | (ef > .86)) or v.min() < 12:
        return False
    i, j, k = FACES.T
    area = np.cross(x[:, :, j]-x[:, :, i], x[:, :, k]-x[:, :, i])
    ref = area[0]
    return np.all((area*ref).sum(-1) > .04*(ref*ref).sum(-1))


def subject(rng, regime, bpm, bank):
    _, T, lag, drift, rot, noise, bias, gap, bad, lv, rv, slow = regime
    size = rng.uniform(.91, 1.07, 2) + np.array([lv, rv])*.06
    ed, fields = anatomy(size)
    while True:
        z = MEAN + SCALE*np.clip(rng.normal(size=MEAN.shape), -2, 2)*.74
        z[:, 0, 0] -= np.array([lv, rv])*2.
        z[:, 1, 0] -= np.array([lv, rv])*2.5
        z[:, 0, 2] += slow*.85
        z[1, 0, 1] += .35
        clean = decode(ed, fields, bank, z, GRID)
        if valid(clean):
            break
    times = (np.arange(T)+rng.uniform(.05, .95, T))/T
    clock = rng.normal(size=(R, 2))
    clock -= clock.mean(0)
    clock *= np.array([.035, .026])*lag/np.maximum(1, np.max(abs(clock), 0)/1.55)
    h = np.stack([np.ones(T), np.sin(times*2*np.pi), np.cos(times*2*np.pi)], 1)
    tau = times[:, None]+clock[:, 0]+h[:, 1:2]*clock[:, 1]
    d = sample(bank, tau)
    base = ed[:, :N].reshape(2, R, A, 3)
    f = fields[:N].reshape(R, A, 3, 8)
    x = base + np.einsum('rack,bkp,trp->tbrac', f, z, d, optimize=True)
    # Short-axis stack acquired over different breath holds.
    motion = h @ rng.normal(size=(R, 3, 4))
    motion *= np.array([[1.2*drift]*3+[.023*rot]])
    motion = motion.transpose(1, 0, 2)[:, None, :, None]
    x += motion[..., :3] + motion[..., 3:]*np.stack(
        [-base[..., 1], base[..., 0], 0*base[..., 0]], -1)
    # Abrupt slice-wide tracking failures superimposed on the slow drift.
    jump = (rng.random((T, 1, R, 1, 1)) < .095)
    x += jump*rng.normal(size=(T, 1, R, 1, 3))*3.6
    x += rng.normal(size=x.shape)*noise
    x += rng.normal(size=(T, 2, R, 1, 1))*bias*f[None, None, :, :, :, 0]
    shape = (T, 2, R, 1)
    sectors = (np.arange(A)-rng.integers(A, size=shape))%A
    corrupt = (rng.random(shape)<bad) & (sectors<rng.integers(2, 6, size=shape))
    x += corrupt[..., None]*rng.normal(size=shape+(3,))*4
    # Persistent shadow and occasional loss of a whole contour.
    start = rng.integers(A, size=(1, 2, R, 1)) + rng.integers(-1, 2, size=shape)
    lost = ((np.arange(A)-start)%A < gap) | (rng.random(shape)<.13)
    x[lost] = np.nan
    data = dict(ed=ed, fields=fields, bank=bank, mean=MEAN, scale=SCALE,
                times=times, xyz=x.reshape(T, 2, N, 3), bpm=np.array(bpm))
    return data, clean, clock


def cohort(seed):
    rng = np.random.default_rng(seed)
    rates = np.repeat([r[0] for r in REGIMES], COUNT)+rng.uniform(-4, 4, len(REGIMES)*COUNT)
    for i, (rate, bank) in enumerate(zip(rates, dynamics(rates))):
        yield subject(rng, REGIMES[i//COUNT], rate, bank)

"""Sequential torso, instrumentation and pacing phantoms."""
import numpy as np
from scipy.signal import lfilter
from utils import plant

FS = plant.FS
SUBJECTS_PER_REGIME = 14
EPOCHS = 5
BASE_SEED = 531902847

# Acquisition and source variation, in the same units as the public contract.
REGIME_SPECS = [
    dict(name="cable_reseat", rho=(.955,.968), sigma=.024, motion=.15, jitter=.062,
         pole=(.22,.50), hp=(.25,.65), noise_ratio=1.4, drift=1., outages=2),
    dict(name="slow_front_end", rho=(.965,.98), sigma=.029, motion=.19, jitter=.075,
         pole=(.52,.72), hp=(.6,1.25), noise_ratio=1.6, drift=1., outages=2),
    dict(name="motion_dropout", rho=(.957,.975), sigma=.026, motion=.36, jitter=.072,
         pole=(.28,.61), hp=(.35,1.), noise_ratio=2.2, drift=.9, outages=3),
    dict(name="axis_excursion", rho=(.96,.978), sigma=.027, motion=.22, jitter=.08,
         pole=(.34,.65), hp=(.45,1.), noise_ratio=1.8, drift=1.55, outages=2),
]


def _make_phase(rng, n_beats, bpm_range, nonstat):
    dt = 1.0 / float(FS)
    t_idx = np.arange(300, dtype=np.float64)
    phases = np.zeros((n_beats, 300), dtype=np.float64)
    for i in range(n_beats):
        bpm0 = rng.uniform(bpm_range[0], bpm_range[1])
        tau = (t_idx[:-1] - 100.0) / 200.0
        slope = rng.uniform(-nonstat, nonstat)
        amp = rng.uniform(-0.5 * nonstat, 0.5 * nonstat)
        freq = rng.uniform(0.6, 1.8)
        ph0 = rng.uniform(0.0, 2.0 * np.pi)
        bpm_t = np.clip(
            bpm0 + slope * tau + amp * np.sin(2.0 * np.pi * freq * tau + ph0),
            46.5, 103.5,
        )
        dphi = (2.0 * np.pi * bpm_t / 60.0) * dt
        p = np.zeros(300, dtype=np.float64)
        p[1:] = np.cumsum(dphi)
        p -= p[100]
        phases[i] = p
    rates_bpm = np.diff(phases, axis=-1) * FS * 60.0 / (2.0 * np.pi)
    assert np.all(rates_bpm >= 45.0) and np.all(rates_bpm <= 105.0)
    assert np.all(phases[:, 100] == 0.0)
    return phases


def _make_jitter(rng, u, max_j):
    j = rng.normal(0.0, max_j * 0.72, len(u))
    X = np.column_stack([np.ones(len(u)), u])
    j -= X @ np.linalg.lstsq(X, j, rcond=None)[0]
    mx = float(np.max(np.abs(j)))
    if mx > max_j:
        j *= (max_j * 0.96) / mx
    j -= X @ np.linalg.lstsq(X, j, rcond=None)[0]
    assert abs(float(j.sum())) < 1e-12
    assert abs(float(np.dot(j, u))) < 1e-12
    assert float(np.max(np.abs(j))) <= .08
    return j.astype(np.float64)


def wiring(order, bias):
    # Express limb terminal potentials relative to the right arm.
    terminals = np.array([[0., 0.], [1., 0.], [0., 1.]])[order]
    pairs = terminals[1:] - terminals[0]
    matrix = plant.M.copy()
    matrix[:6, :2] = plant.LEADS @ pairs
    matrix[6:, :2] = -bias @ pairs
    return matrix


def _initial(rng):
    width = np.array([.18, .075, .088, .074, .30]) * rng.uniform(.92, 1.08, 5)
    center = np.array([-.98, -.245, 0., .25, 1.52]) + rng.uniform(-.026, .026, 5)
    peaks = np.array([
        [.10,-.08,.62,-.13,.20], [.13,-.10,.92,-.17,.27],
        [.06,-.04,.25,-.82,-.11], [.08,-.06,.52,-.96,.26],
        [.09,-.08,.90,-.64,.37], [.10,-.10,1.12,-.32,.34],
        [.09,-.11,.98,-.16,.28], [.08,-.09,.80,-.09,.21],
    ]) * rng.uniform(.74, 1.26, (8, 5))
    if rng.random() < .4:
        peaks[2, 4] *= -1
    slope = peaks * rng.uniform(-.30, .30, (8, 5))
    slope[:, 4] = peaks[:, 4] * rng.uniform(-.9, .9, 8)
    x = np.r_[peaks.ravel(), slope.ravel(), rng.uniform(-.22,.22,5),
              rng.uniform(-.28,.28,5), rng.uniform(.89,1.11,5)]
    return center, width, x


def _process(rng, scale):
    # Spatial modes of the bench torso and recovery-time variability.
    chest = np.linspace(-1, 1, 6)
    axis = np.r_[.70, -.65, np.cos(1.7*chest + rng.uniform(-1, 1))]
    breath = np.r_[.5,.8,.67,.9,1.,.96,.82,.65]
    load = np.zeros((95, 4))
    load[:40, 0] = np.outer(axis, [.008,-.014,.068,.046,.019]).ravel()
    load[:40, 1] = np.outer(breath, [.009,-.009,.041,-.028,.024]).ravel()
    load[40:80, 1] = .25*load[:40, 1]
    load[4:40:5, 2] = .021*breath
    load[84, 2] = .053
    load[94, 2] = .026
    load[81:84, 3] = [.032,.048,.054]
    load[91:94, 3] = [.012,.024,.018]
    sd = np.r_[np.tile([.0025,.003,.005,.004,.003],8), np.full(40,.0012),
               [.014,.01,.008,.01,.012], np.full(5,.004), np.full(5,.006)]
    return scale*load, scale*sd


def _unpack(x, center, width):
    w = width*x[90:]
    a, b = x[:80].reshape(2,8,5)*7.5/w**2
    return center+x[80:85]*width, x[85:90]*width, w, a, b


def generate_subject(regime_idx, subject_idx):
    """One yield per committed visit. The next visit does not exist at fit time."""
    spec = REGIME_SPECS[regime_idx]
    rng = np.random.default_rng([BASE_SEED, regime_idx, subject_idx+22])
    center, width, x = _initial(rng)
    load, sd = _process(rng, spec['drift'])
    order = np.arange(3)
    for epoch in range(EPOCHS):
        if epoch:
            x = x + load @ rng.normal(size=4) + sd*rng.normal(size=95)
            if regime_idx == 0 or rng.random() < .78:
                order = rng.permutation(3)
        eta = _unpack(x, center, width)
        c, d, w, a, b = eta
        assert np.all(np.diff(c)-abs(np.diff(d)) >= .04)
        assert np.all(abs(a)+abs(b) <= 6000) and np.all(abs(c)+abs(d) <= 2.95)
        assert np.all((w >= .035) & (w <= .5))
        u = np.empty(10)
        u[:5] = -np.linspace(.19,.92,5) + rng.uniform(-.065,.065,5)
        u[5:] = np.linspace(.19,.92,5) + rng.uniform(-.065,.065,5)
        u -= u.mean()
        u /= max(1., np.max(abs(u))/.99)
        rng.shuffle(u)
        phase = _make_phase(rng, 10, (54,96), 6)
        jitter = _make_jitter(rng, u, spec['jitter'])
        bias = rng.uniform(-.077,.077,(6,2))
        mat = wiring(order, bias)
        source = plant.render(eta,u,phase-jitter[:,None])[:,[0,1,6,7,8,9,10,11]]
        pole = float(rng.uniform(*spec['pole']))
        dial = float(pole + rng.uniform(-.115,.115))
        hp = float(np.exp(-2*np.pi*rng.uniform(*spec['hp'])/FS))
        lp = lfilter([1-pole], [1,-pole], mat @ source)
        y = lfilter([1,-1], [1,-hp], lp)
        rho = float(rng.uniform(*spec['rho']))
        sigma = spec['sigma'] * spec['noise_ratio']**rng.uniform(-.5,.5,(10,12))
        innovation = rng.normal(size=y.shape)*sigma[...,None]
        innovation[...,1:] *= np.sqrt(1-rho*rho)
        y += lfilter([1], [1,-rho], innovation)
        y += rng.uniform(-1.2,1.2,(10,12,1)) + rng.uniform(-.7,.7,(10,12,1))*np.linspace(-1,1,300)
        for i,j in zip(*np.where(rng.random((10,12)) < spec['motion'])):
            start = rng.integers(20,280)
            y[i,j,start:] += rng.choice([-1,1])*rng.uniform(.16,.64)
            if rng.random() < .65:
                n = rng.integers(4,14)
                y[i,j,start:start+n] += rng.normal(size=n)*rng.uniform(.06,.19)
        for j in range(12):
            for sign in (-1,1):
                n = rng.integers(0,2) if not epoch else rng.integers(1,3)
                y[rng.choice(np.flatnonzero(u*sign>0),n,replace=False),j] = np.nan
        if epoch:
            lost = rng.choice(np.arange(6,12), spec['outages'], replace=False)
            y[:,lost] = np.nan
            # Challenge-specific censoring on two other precordial channels.
            for j in rng.choice([index for index in range(6,12) if index not in lost],2,replace=False):
                y[u*rng.choice([-1,1])>0,j] = np.nan
        assert np.max(abs(u))<=1 and abs(u.sum())<1e-12 and np.unique(u).size==10
        query = rng.uniform([-.95,-.43,.13,.58],[-.58,-.13,.43,.95])
        rng.shuffle(query)
        clocks = _make_phase(rng, 4, (55,95), 7)
        truth = plant.render(eta,query,clocks)
        assert abs(truth).max() <= 5
        data = dict(y=y, phase=phase, u=u, center=center.copy(), width=width.copy(),
                    sigma=sigma, rho=rho, epoch=epoch, bias=bias, dial=dial, hp=hp,
                    load=load.copy(), sd=sd.copy())
        yield dict(data=data, eta_true=eta, u_q=query, phase_q=clocks, T_q=truth,
                   probe_seed=int(rng.integers(1,2**31)))

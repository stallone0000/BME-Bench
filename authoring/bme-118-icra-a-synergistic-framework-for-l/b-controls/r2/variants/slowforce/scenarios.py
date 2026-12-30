"""Hidden workload generator: seven commissioning regimes, two runs each."""
import numpy as np

from rig import CABLES, clearance

APPROACH = 18

BASE = dict(
    resp=(0.45, 0.75), play=(0.06, 0.20), gain=(0.92, 1.08), weight=(0.04, 0.17),
    ext_center=1.6, pull_center=0.9, ext_amp=1.3, pull_amp=0.55, period=(46.0, 90.0),
    reversal=False, seg=(9, 14),
    force_amp=0.05, force_period=(25.0, 60.0), jump_p=0.02, jump=0.06,
    drop_p=0.05, drop_len=(2, 6), drop_both=0.3,
    sleeve_amp=0.8, sleeve_period=(45.0, 90.0),
    gap=(7.6, 10.5), gap_period=(30.0, 60.0), radius=(3.0, 6.0),
    depth=((6.0, 14.0), (16.0, 25.0)), depth_amp=2.5, depth_period=(40.0, 80.0), spin=0.02,
)

REGIMES = [
    ('spool_lag', dict(resp=(0.40, 0.50), play=(0.18, 0.27))),
    ('gust_load', dict(weight=(0.17, 0.21), force_amp=0.08, jump_p=0.06, jump=0.15)),
    ('occlusion', dict(drop_p=0.10, drop_len=(10, 24), drop_both=0.75)),
    ('sleeve_drift', dict(sleeve_amp=1.6, sleeve_period=(35.0, 60.0))),
    ('zone_crossing', dict(gap=(7.2, 10.0), depth=((5.0, 18.0), (12.0, 26.0)), depth_amp=7.0,
                           depth_period=(28.0, 48.0), spin=0.05)),
    ('reversal', dict(reversal=True, play=(0.12, 0.25), seg=(8, 12))),
    ('axial_wave', dict(ext_amp=2.6, ext_center=2.2, period=(38.0, 64.0), depth=((7.0, 15.0), (20.0, 27.0)))),
]


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _frame(t):
    t = t / np.linalg.norm(t)
    ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - t * (ref @ t)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(t, e1)


def _waves(rng, K, n, amp, period):
    t = np.arange(K)[:, None]
    out = np.zeros((K, n))
    for h, frac in enumerate((0.75, 0.25)):
        T = rng.uniform(*period, n) / (1 + h * 1.7)
        out += frac * amp * np.sin(2 * np.pi * t / T + rng.uniform(0, 2 * np.pi, n))
    return out


def _reversal(rng, K, n, amp, seg):
    out = np.zeros((K, n))
    for ch in range(n):
        knots, vals, k = [0], [rng.uniform(-1, 1)], 0
        while k < K:
            k += int(rng.integers(seg[0], seg[1] + 1))
            knots.append(k)
            vals.append(-np.sign(vals[-1]) * rng.uniform(0.4, 1.0))
        out[:, ch] = np.interp(np.arange(K), knots, vals)
    ker = np.ones(5) / 5
    pad = np.vstack([out[:1].repeat(4, 0), out])
    sm = np.stack([np.convolve(pad[:, c], ker, 'valid') for c in range(n)], 1)
    return sm * amp


def make(sim, seed, regime):
    name, over = REGIMES[regime]
    p = dict(BASE, **over)
    rng = np.random.default_rng(seed)
    N = int(rng.integers(54, 73))
    K = APPROACH + N
    scen = dict(name=name, seed=seed, N=N, K=K)
    scen['response'] = rng.uniform(*p['resp'], 9)
    play = np.zeros(9)
    gain = np.ones(9)
    play[CABLES] = rng.uniform(*p['play'], 6)
    gain[CABLES] = rng.uniform(*p['gain'], 6)
    scen['play'], scen['gain'] = play, gain
    scen['weight'] = float(rng.uniform(*p['weight']))
    # reference motion in effective input space
    amp = np.tile([p['ext_amp'], p['pull_amp'], p['pull_amp']], 3)
    center = rng.uniform(-1, 1, 9) * np.tile([p['ext_center'], p['pull_center'], p['pull_center']], 3)
    if p['reversal']:
        motion = _reversal(rng, K + 1, 9, amp, p['seg'])
    else:
        motion = _waves(rng, K + 1, 9, amp, p['period'])
    ramp = smoothstep(np.arange(K + 1) / 16.0)
    qref = ramp[:, None] * (center + motion)
    sim.set_loads((0.0, 0.0, -scen['weight']), (0.0, 0.0, -1.0))
    Pref = sim.shape(qref * 1e-3) * 1e3
    scen['qref'] = qref
    scen['goals'] = Pref[:K, 30].copy()
    ax = Pref[:K, 30] - Pref[:K, 25]
    scen['axis'] = ax / np.linalg.norm(ax, axis=1)[:, None]
    # moving sleeve mounts
    off = _waves(rng, K, 6, p['sleeve_amp'], p['sleeve_period']).reshape(K, 2, 3)
    off *= ramp[:K, None, None]
    scen['sleeves'] = np.stack([Pref[:K, 10], Pref[:K, 20]], 1) + off
    # protected spheres
    zones = np.zeros((K, 2, 4))
    t = np.arange(K)
    for j in range(2):
        rad = rng.uniform(*p['radius'])
        s0 = rng.uniform(*p['depth'][j])
        s = np.clip(s0 + p['depth_amp'] * np.sin(2 * np.pi * t / rng.uniform(*p['depth_period'])
                                                 + rng.uniform(0, 2 * np.pi)), 4.0, 27.0)
        th = rng.uniform(0, 2 * np.pi) + p['spin'] * t * rng.choice([-1, 1])
        g = p['gap'][0] + (p['gap'][1] - p['gap'][0]) * 0.5 * (
            1 + np.sin(2 * np.pi * t / rng.uniform(*p['gap_period']) + rng.uniform(0, 2 * np.pi)))
        g = g + 8.0 * (1 - smoothstep(t / 14.0))
        for k in range(K):
            P = Pref[k]
            i = int(np.floor(s[k]))
            f = s[k] - i
            pt = (1 - f) * P[i] + f * P[i + 1]
            e1, e2 = _frame(P[min(i + 2, 30)] - P[max(i - 1, 0)])
            n = np.cos(th[k]) * e1 + np.sin(th[k]) * e2
            cen = pt + (rad + g[k]) * n
            for _ in range(8):
                G = clearance(P, cen, rad)
                if G >= g[k] - 1e-3:
                    break
                cen = cen + (g[k] - G + 1e-3) * n
            zones[k, j] = [*cen, rad]
    scen['zones'] = zones
    # unobserved lateral tip force
    F = _waves(rng, K + 1, 2, p['force_amp'], p['force_period'])
    level = np.zeros(2)
    for k in range(K + 1):
        if rng.random() < p['jump_p']:
            level = rng.uniform(-p['jump'], p['jump'], 2)
        F[k] += level
    scen['force'] = np.clip(F, -0.2, 0.2)
    # marker dropout of intermediate rows
    drop = np.zeros((K, 2), bool)
    k = 0
    while k < K:
        if rng.random() < p['drop_p']:
            L = int(rng.integers(p['drop_len'][0], p['drop_len'][1] + 1))
            u = rng.random()
            rows = [0, 1] if u < p['drop_both'] else [int(rng.integers(0, 2))]
            for r in rows:
                drop[k:k + L, r] = True
            k += L
        else:
            k += 1
    scen['dropout'] = drop
    bq = rng.uniform(-1, 1, (14, 9)) * np.tile([6.0, 4.0, 4.0], 3)
    bq[12:] = rng.uniform(-1, 1, (2, 9)) * np.tile([0.5, 0.2, 0.2], 3)
    scen['bench_q'] = bq
    return scen

BASE.update(force_amp=0.03, force_period=(70.0,130.0), jump_p=0.01, jump=0.05)
REGIMES[1] = ('gust_load', dict(weight=(0.17, 0.21), force_amp=0.04, jump_p=0.03, jump=0.09))
REGIMES[5] = ('reversal', dict(reversal=True, play=(0.12, 0.25), seg=(14, 22)))

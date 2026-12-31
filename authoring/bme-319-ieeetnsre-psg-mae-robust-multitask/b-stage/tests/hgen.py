"""Independent hidden workload generator (Role B).

Implements the sensor model of CONTRACT.md:
  x[a,c,t] = X[c,t] + beta[a,c] g[a,t] U[a,t] + lambda[a,c] V[t] + noise[a,c,t]
on visible entries, with complementary per-patch bank masks.
Every epoch is generated from its own fixed seed, so the workload is fully
reproducible and epochs are independent.
"""
import numpy as np

FS = 100.0
N = 3000
NP = 10
PL = 300
STATES = ("W", "N1", "N2", "N3", "R")
ROOT_SEED = 0x5EED_B319


# ----------------------------------------------------------------- helpers
def _unit(v):
    v = v - v.mean()
    s = v.std()
    return v / s if s > 0 else v


def shaped_noise(rng, lo, hi, slope=0.0, n=N, edge=0.15):
    """Gaussian noise with a smooth band-pass power spectrum ~ f^-slope."""
    f = np.fft.rfftfreq(n, 1.0 / FS)
    spec = np.zeros_like(f)
    w = max(edge * (hi - lo), 0.05)
    up = 0.5 * (1 + np.tanh((f - lo) / (0.25 * w + 1e-9)))
    dn = 0.5 * (1 - np.tanh((f - hi) / (0.25 * w + 1e-9)))
    fp = np.maximum(f, 0.05)
    spec = up * dn * fp ** (-slope / 2.0)
    z = rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)
    v = np.fft.irfft(z * spec, n)
    return _unit(v)


def smooth_env(rng, fc, n=N):
    return shaped_noise(rng, 0.0, fc, 0.0, n, edge=0.5)


def bump(t, t0, dur, rise=0.15):
    """Smooth plateau window between t0 and t0+dur (seconds)."""
    r = max(rise, 1e-3)
    return 0.25 * (1 + np.tanh((t - t0) / r)) * (1 - np.tanh((t - t0 - dur) / r))


T = np.arange(N) / FS


# --------------------------------------------------------------- clean PSG
def packets(rng, count, fmin, fmax, dmin, dmax, amp):
    out = np.zeros(N)
    for _ in range(count):
        d = rng.uniform(dmin, dmax)
        t0 = rng.uniform(-0.3 * d, 30 - 0.7 * d)
        f0 = rng.uniform(fmin, fmax)
        env = np.exp(-0.5 * ((T - t0 - d / 2) / (d / 4.5)) ** 2)
        out += amp * rng.uniform(0.6, 1.4) * env * np.sin(2 * np.pi * f0 * T + rng.uniform(0, 2 * np.pi))
    return out


def k_complexes(rng, count, amp):
    out = np.zeros(N)
    for _ in range(count):
        t0 = rng.uniform(0.5, 29.0)
        w = rng.uniform(0.18, 0.35)
        x = (T - t0) / w
        out += amp * rng.uniform(0.7, 1.3) * (-x * np.exp(-0.5 * x ** 2) * 1.6 - 0.4 * np.exp(-0.5 * ((T - t0 - 2.2 * w) / (1.5 * w)) ** 2))
    return out


def eeg_shared(rng, st, p):
    bg = shaped_noise(rng, 0.5, 30, rng.uniform(1.0, 1.7))
    s = 0.9 * bg
    if st == "W":
        alpha = shaped_noise(rng, 8.0, 12.0, 0, edge=0.3) * (0.6 + 0.4 * np.abs(smooth_env(rng, 0.3)))
        s += rng.uniform(0.6, 1.3) * alpha + rng.uniform(0.15, 0.45) * shaped_noise(rng, 16, 28)
    elif st == "N1":
        s += rng.uniform(0.5, 0.9) * shaped_noise(rng, 4, 7.5, edge=0.3)
        s += packets(rng, rng.integers(0, 3), 3.0, 6.0, 0.4, 0.9, 1.2)
    elif st == "N2":
        s += packets(rng, rng.integers(2, 7), 11.0, 15.0, 0.5, 2.0, rng.uniform(0.7, 1.3))
        s += k_complexes(rng, rng.integers(0, 3), rng.uniform(2.0, 3.5))
        s += 0.5 * shaped_noise(rng, 0.5, 2.0, 0.5)
    elif st == "N3":
        s += rng.uniform(1.6, 2.8) * shaped_noise(rng, 0.5, 2.0, 0.8, edge=0.4)
        s += packets(rng, rng.integers(0, 2), 11.5, 14.0, 0.5, 1.2, 0.5)
    else:  # REM
        s += rng.uniform(0.4, 0.8) * shaped_noise(rng, 2.0, 6.0, edge=0.3)
        s += packets(rng, rng.integers(1, 4), 2.0, 4.5, 0.6, 1.6, 1.0)
        s += rng.uniform(0.1, 0.4) * shaped_noise(rng, 8.0, 11.0, edge=0.3)
    # arousals: faster activity crossing patches
    for _ in range(rng.poisson(p["arousal"])):
        t0 = rng.uniform(0, 28)
        d = rng.uniform(1.0, 5.0)
        s += rng.uniform(0.8, 1.8) * bump(T, t0, d, 0.3) * shaped_noise(rng, 15, 30)
    return s


def eye_component(rng, st, p):
    e = np.zeros(N)
    if st == "W":
        for _ in range(rng.poisson(3)):  # blinks
            t0 = rng.uniform(0, 29.6)
            e += rng.uniform(2, 4) * np.exp(-0.5 * ((T - t0) / rng.uniform(0.06, 0.12)) ** 2)
        for _ in range(rng.poisson(4)):  # saccades
            t0 = rng.uniform(0, 29.5)
            e += rng.choice([-1, 1]) * rng.uniform(1, 2.5) * (0.5 * (1 + np.tanh((T - t0) / 0.04))) * np.exp(-np.maximum(T - t0, 0) / rng.uniform(0.6, 1.8))
    elif st == "N1":
        e += rng.uniform(1.5, 3) * shaped_noise(rng, 0.1, 0.6, 0.5, edge=0.4)
    elif st == "R":
        for _ in range(rng.poisson(p["rem_density"])):
            t0 = rng.uniform(0, 29.6)
            e += rng.choice([-1, 1]) * rng.uniform(1.5, 3.5) * (0.5 * (1 + np.tanh((T - t0) / 0.05))) * np.exp(-np.maximum(T - t0, 0) / rng.uniform(0.3, 1.0))
    # keep ocular content principally below 4 Hz
    F = np.fft.rfft(e)
    f = np.fft.rfftfreq(N, 1 / FS)
    F *= 1.0 / (1.0 + (f / 4.0) ** 6)
    return np.fft.irfft(F, N)


def chin(rng, st, p):
    carrier = shaped_noise(rng, 16.0, 38.0, rng.uniform(-0.5, 0.5), edge=0.2)
    tone = {"W": 1.0, "N1": 0.75, "N2": 0.55, "N3": 0.5, "R": 0.15}[st]
    env = tone * np.exp(0.2 * smooth_env(rng, 0.15))
    nb = rng.poisson(p["burst"] * (1.6 if st in ("W", "R") else 0.6))
    for _ in range(nb):
        t0 = rng.uniform(-0.5, 29.5)
        d = rng.uniform(0.08, 0.4) if st == "R" else rng.uniform(0.4, 3.0)
        env = env + rng.uniform(2.0, 6.0) * bump(T, t0, d, 0.04)
    return carrier * env


def flow(rng, st, p):
    f0 = rng.uniform(0.15, 0.4)
    finst = f0 * (1 + 0.12 * smooth_env(rng, 0.05) * (1.8 if st in ("W", "R") else 1.0))
    ph = 2 * np.pi * np.cumsum(finst) / FS + rng.uniform(0, 2 * np.pi)
    a2, a3 = rng.uniform(0.1, 0.35), rng.uniform(0.0, 0.15)
    w = np.sin(ph) + a2 * np.sin(2 * ph + rng.uniform(0, 2 * np.pi)) + a3 * np.sin(3 * ph + rng.uniform(0, 2 * np.pi))
    amp = 1 + 0.12 * smooth_env(rng, 0.06)
    if rng.uniform() < p["attn"]:
        d = rng.uniform(9.0, 20.0)
        t0 = rng.uniform(-3.0, 30.0 - d * 0.6)
        depth = rng.uniform(0.0, 0.25)
        win = bump(T, t0, d, rng.uniform(0.6, 1.5))
        rec = bump(T, t0 + d, rng.uniform(4, 8), 0.8)
        amp = amp * (1 - (1 - depth) * win) * (1 + rng.uniform(0.2, 0.7) * rec)
    fl = amp * w + rng.uniform(0.02, 0.07) * shaped_noise(rng, 0.6, 3.0)
    return fl


def clean_psg(rng, st, p):
    s = eeg_shared(rng, st, p)
    cs = rng.uniform(0.65, 0.9)
    ch0 = cs * s + np.sqrt(1 - cs ** 2) * 1.2 * shaped_noise(rng, 0.5, 30, rng.uniform(0.8, 1.6))
    ch1 = rng.uniform(0.85, 1.15) * cs * s + np.sqrt(1 - cs ** 2) * 1.2 * shaped_noise(rng, 0.5, 30, rng.uniform(0.8, 1.6))
    eye = eye_component(rng, st, p)
    eog = eye + rng.uniform(0.3, 0.8) * _unit(ch1) * (np.std(eye) + 0.5) + 0.1 * shaped_noise(rng, 0.5, 20, 1.0)
    X = np.stack([ch0, ch1, eog, chin(rng, st, p), flow(rng, st, p)])
    X = X - np.median(X, axis=1, keepdims=True)
    X = X / X.std(axis=1, keepdims=True)
    return X


# ------------------------------------------------------------ interference
def monitors(rng, p):
    ws = []
    shared = shaped_noise(rng, 0.2, 49.0, 0.0)
    rho = rng.uniform(*p["mon_rho"])
    for a in range(2):
        w = rng.uniform(0.6, 1.0) * rng.standard_normal(N)
        w += rng.uniform(0.3, 1.0) * shaped_noise(rng, *p["mon_band"][a], slope=rng.uniform(0, 1.5))
        if rng.uniform() < p["pulse"]:
            hr = rng.uniform(0.9, 1.6)
            ph = (T * hr + rng.uniform()) % 1.0
            w += rng.uniform(0.5, 1.5) * np.exp(-0.5 * ((ph - 0.2) / 0.04) ** 2)
        for _ in range(rng.poisson(p["tones"])):
            w += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * rng.uniform(5, 45) * T + rng.uniform(0, 6.3))
        for _ in range(rng.poisson(p["transients"])):
            t0 = rng.uniform(0, 30)
            w += rng.choice([-1, 1]) * rng.uniform(1, 4) * (T >= t0) * np.exp(-np.maximum(T - t0, 0) / rng.uniform(0.05, 0.8))
        w = _unit(w)
        w = np.sqrt(1 - rho) * w + np.sqrt(rho) * shared
        ws.append(_unit(w))
    return np.stack(ws)


def impulse(rng):
    """12-tap path for lags -3..8 (index d+3), ringing / multi-lobe."""
    d = np.arange(-3, 9)
    d0 = rng.integers(-3, 2)
    tau = rng.uniform(0.8, 4.0)
    om = rng.uniform(0.0, 2.6)
    h = np.where(d >= d0, np.exp(-(d - d0) / tau) * np.cos(om * (d - d0) + rng.uniform(-0.8, 0.8)), 0.0)
    if rng.uniform() < 0.6:
        d1 = rng.integers(0, 8)
        h += rng.uniform(-0.8, 0.8) * np.exp(-0.5 * ((d - d1) / rng.uniform(0.5, 1.5)) ** 2)
    h += 0.05 * rng.standard_normal(12)
    return h / np.sqrt((h ** 2).sum())


def apply_path(w, h):
    # y[t] = sum_d h[d] w[t-d], zero outside epoch
    y = np.zeros(N)
    for k, d in enumerate(range(-3, 9)):
        if d >= 0:
            y[d:] += h[k] * w[:N - d]
        else:
            y[:N + d] += h[k] * w[-d:]
    return y


def gain(rng, p):
    lg = p["g_var"] * rng.uniform(0.6, 1.0) * smooth_env(rng, rng.uniform(0.15, 0.8))
    g = np.exp(lg)
    for _ in range(rng.poisson(p["contact"])):
        t0 = rng.uniform(1, 29)
        g = g * (1 + rng.uniform(-0.3, 0.4) * 0.5 * (1 + np.tanh((T - t0) / rng.uniform(0.01, 0.06))))
    for _ in range(rng.poisson(p["surge"])):
        t0 = rng.uniform(0, 29)
        g = g * (1 + rng.uniform(0.3, 1.0) * bump(T, t0, rng.uniform(0.3, 2.0), 0.05))
    g = np.maximum(g, 0.15)
    return g / g.mean() * rng.uniform(0.95, 1.05)


def common_return(rng, p):
    broad = rng.standard_normal(N)
    lo, hi = p["v_band"] if p["v_band"] is not None else [(0.15, 0.5), (2.0, 14.0), (16.0, 36.0)][rng.integers(0, 3)]
    col = shaped_noise(rng, lo, hi, 0.0, edge=0.3)
    mix = rng.uniform(*p["v_mix"])
    v = np.sqrt(1 - mix) * broad + np.sqrt(mix) * col
    env = np.exp(p["v_drift"] * smooth_env(rng, 0.1))
    for _ in range(rng.poisson(p["v_surge"])):
        t0 = rng.uniform(-1, 29.5)
        env = env * (1 + rng.uniform(1.0, 3.0) * bump(T, t0, rng.uniform(0.3, 5.0), 0.1))
    v = v * env
    v = v - v.mean()
    return v / np.sqrt((v ** 2).mean()) * rng.uniform(0.17, 0.38)


def make_mask(rng, p_switch):
    while True:
        sel = []
        cur = rng.permutation(5)[:3]
        for i in range(NP):
            if i > 0 and rng.uniform() < p_switch:
                cur = rng.permutation(5)[:3]
            sel.append(np.sort(cur))
        m0 = np.zeros((5, NP))
        for i, s in enumerate(sel):
            m0[s, i] = 1
        cnt = m0.sum(1)
        if (cnt >= 2).all() and (cnt <= NP - 2).all():
            break
    m0 = np.repeat(m0, PL, axis=1)
    return np.stack([m0, 1 - m0])


def make_epoch(seed, p, clean=False, zero_patch=False):
    rng = np.random.default_rng(seed)
    st = STATES[rng.choice(5, p=p["states"])]
    X = clean_psg(rng, st, p)
    m = make_mask(rng, p["switch"])
    w = monitors(rng, p)
    if clean:
        obs = np.stack([X, X])
    else:
        U = np.zeros((2, N))
        for a in range(2):
            loc = apply_path(w[a], impulse(rng))
            oth = apply_path(w[1 - a], impulse(rng))
            oth = oth / oth.std() * loc.std() * rng.uniform(*p["cross"])
            u = loc + oth
            U[a] = u / np.sqrt((u ** 2).mean())
        beta = rng.choice([-1, 1], size=(2, 5)) * rng.uniform(*p["beta"], size=(2, 5))
        lam = rng.choice([-1, 1], size=(2, 5)) * rng.uniform(0.65, 1.40, size=(2, 5))
        g = np.stack([gain(rng, p), gain(rng, p)])
        V = common_return(rng, p)
        sig = rng.uniform(*p["noise"])
        obs = (X[None] + beta[:, :, None] * (g * U)[:, None, :] + lam[:, :, None] * V[None, None, :]
               + sig * rng.standard_normal((2, 5, N)))
    x = (obs * m).astype(np.float32)
    if zero_patch:
        i = int(rng.integers(0, NP))
        x[:, :, i * PL:(i + 1) * PL] = 0.0
    return x, m.astype(np.float32), w.astype(np.float32), X.astype(np.float32), st


# -------------------------------------------------------------- regimes
BASE = dict(
    states=[0.15, 0.15, 0.35, 0.15, 0.20], arousal=0.3, rem_density=6, burst=1.0, attn=0.3,
    mon_rho=(0.0, 0.4), mon_band=[(0.5, 20.0), (5.0, 40.0)], pulse=0.4, tones=0.5, transients=0.5,
    cross=(0.18, 0.58), beta=(0.6, 2.65), g_var=0.18, contact=0.3, surge=0.3,
    v_band=None, v_mix=(0.3, 0.7), v_drift=0.3, v_surge=0.5, noise=(0.04, 0.10), switch=0.5,
)


def _r(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


REGIMES = [
    ("mixed_reference", _r()),
    ("slow_wave_n3", _r(states=[0.02, 0.03, 0.2, 0.7, 0.05], attn=0.15)),
    ("rem_atonia_twitch", _r(states=[0.05, 0.05, 0.1, 0.0, 0.8], rem_density=10, burst=2.0)),
    ("wake_arousal_bursts", _r(states=[0.6, 0.2, 0.15, 0.0, 0.05], arousal=1.5, burst=2.0)),
    ("apnea_attenuation", _r(attn=0.95, v_band=(0.15, 0.5), v_mix=(0.4, 0.8))),
    ("strong_cross_coupled_pickup", _r(beta=(1.8, 2.65), cross=(0.40, 0.58), mon_rho=(0.3, 0.6))),
    ("contact_drift_surges", _r(g_var=0.35, contact=1.5, surge=1.5)),
    ("common_return_surges", _r(v_surge=2.5, v_drift=0.6, v_mix=(0.5, 0.9))),
    ("cortical_muscle_band_return", _r(v_band=(16.0, 36.0), v_mix=(0.5, 0.9), burst=1.5)),
    ("high_noise_low_snr", _r(noise=(0.08, 0.10))),
    ("rapid_switching", _r(switch=1.0, tones=1.5, pulse=0.8)),
    ("sticky_switching_tonal_monitors", _r(switch=0.15, tones=2.0, transients=1.5, mon_rho=(0.4, 0.7))),
]

B_SCORED = 120


def regime_batch(ri, B=B_SCORED, base_seed=ROOT_SEED):
    name, p = REGIMES[ri]
    xs, ms, ws, Xs, sts = [], [], [], [], []
    for b in range(B):
        x, m, w, X, st = make_epoch([base_seed, ri, b], p)
        xs.append(x); ms.append(m); ws.append(w); Xs.append(X); sts.append(st)
    x = np.concatenate(xs, 0)  # rows 2b+a
    m = np.concatenate(ms, 0)
    w = np.concatenate(ws, 0)
    X = np.stack(Xs, 0)
    return x, m, w, X, sts


def probe_batches(base_seed=ROOT_SEED):
    p = REGIMES[0][1]
    e1 = make_epoch([base_seed, 900, 1], p)
    e2 = make_epoch([base_seed, 900, 2], p)
    pair = [np.concatenate([e1[k], e2[k]], 0) for k in range(3)]
    swap = [np.concatenate([e2[k], e1[k]], 0) for k in range(3)]
    single = [e1[k] for k in range(3)]
    zp = make_epoch([base_seed, 901, 0], p, zero_patch=True)[:3]
    cl = make_epoch([base_seed, 902, 0], p, clean=True)[:3]
    return dict(pair=pair, swap=swap, single=single, zero_patch=list(zp), clean=list(cl))
